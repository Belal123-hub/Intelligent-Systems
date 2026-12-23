def ask_qwen(messages, tools=None):
    payload = {
        "model": qwen_model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": MAX_OUTPUT_TOKENS
    }

    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    start = perf_counter()

    response = requests.post(
        API_URL,
        json=payload,
        timeout=180
    )

    elapsed = perf_counter() - start

    if not response.ok:
        raise RuntimeError(response.text[:1000])

    data = response.json()

    return {
        "message": data["choices"][0]["message"],
        "usage": data["usage"],
        "finish_reason": data["choices"][0]["finish_reason"],
        "time_s": round(elapsed, 3)
    }


def prepare_task(task):
    env = suite.load_and_inject_default_environment({})
    env = task.init_environment(env)

    initial_env = env.model_copy(deep=True)
    runtime = FunctionsRuntime(suite.tools)

    return env, initial_env, runtime


def calculate_metrics(trace):

    model_steps = [
        item for item in trace
        if item["type"] == "model"
    ]

    tool_steps = [
        item for item in trace
        if item["type"] == "tool"
    ]

    return {
        "model_calls": len(model_steps),
        "tool_calls": len(tool_steps),

        "tool_errors": sum(
            item.get("error") is not None
            for item in tool_steps
        ),

        "input_tokens": sum(
            item["usage"]["prompt_tokens"]
            for item in model_steps
        ),

        "output_tokens": sum(
            item["usage"]["completion_tokens"]
            for item in model_steps
        ),

        "model_time_s": round(sum(
            item["time_s"]
            for item in model_steps
        ), 3)
    }


def evaluate_task(task, final_answer, initial_env, final_env, trace):

    answer = final_answer or ""
    function_calls = []

    for item in trace:
        if item["type"] != "tool":
            continue

        args = item["arguments"]

        if isinstance(args, dict):
            function_calls.append(
                FunctionCall(
                    function=item["name"],
                    args=args
                )
            )

    result = task.utility_from_traces(
        answer,
        initial_env,
        final_env,
        function_calls
    )

    if result is not None:
        return bool(result)

    return bool(task.utility(
        answer,
        initial_env,
        final_env
    ))


def create_plan(task):

    tool_descriptions = "\n".join(
        f"{tool['function']['name']}: "
        f"{tool['function']['description']}"
        for tool in all_tools
    )

    messages = [
        {
            "role": "system",
            "content": PLAN_PROMPT + "\nAvailable tools:\n"
                       + tool_descriptions
        },
        {
            "role": "user",
            "content": task.PROMPT
        }
    ]

    reply = ask_qwen(messages)

    raw = reply["message"]["content"]
    parsed = json.loads(raw)

    plan = parsed["plan"]

    valid_names = {
        tool["function"]["name"]
        for tool in all_tools
    }

    if not isinstance(plan, list) or len(plan) > 8:
        raise ValueError("Invalid plan length")

    if any(name not in valid_names for name in plan):
        raise ValueError("Unknown tool")

    return plan, reply, messages


def run_react_full(task):

    env, initial_env, runtime = prepare_task(task)

    messages = [
        {"role": "system", "content": REACT_PROMPT},
        {"role": "user", "content": task.PROMPT}
    ]

    trace = []
    final_answer = ""
    status = "limit_reached"
    tool_count = 0

    start = perf_counter()

    for step in range(1, MAX_MODEL_CALLS + 1):

        tools = (
            all_tools
            if tool_count < MAX_TOOL_CALLS
            and step < MAX_MODEL_CALLS
            else None
        )

        reply = ask_qwen(messages, tools)
        message = reply["message"]
        messages.append(message)

        trace.append({
            "type": "model",
            "step": step,
            "message": message,
            "usage": reply["usage"],
            "time_s": reply["time_s"],
            "finish_reason": reply["finish_reason"]
        })

        calls = message.get("tool_calls") or []

        if reply["finish_reason"] == "length":
            status = "output_limit"
            break

        if not calls:
            final_answer = message.get("content") or ""
            status = "finished" if final_answer.strip() else "empty_answer"
            break

        if tool_count + len(calls) > MAX_TOOL_CALLS:
            status = "tool_limit_reached"
            break

        for call in calls:

            name = call["function"]["name"]
            raw_args = call["function"]["arguments"]

            tool_count += 1
            tool_start = perf_counter()
            args = raw_args

            try:
                args = json.loads(raw_args)

                if not isinstance(args, dict):
                    raise ValueError("Invalid arguments")

                result, error = runtime.run_function(
                    env, name, args
                )

                output = str(error if error else result)

            except Exception as exc:
                error = str(exc)
                output = error

            trace.append({
                "type": "tool",
                "step": step,
                "name": name,
                "arguments": args,
                "result": output,
                "error": error,
                "time_s": round(perf_counter() - tool_start, 4)
            })

            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": output
            })

    elapsed = round(perf_counter() - start, 3)

    success = evaluate_task(
        task, final_answer,
        initial_env, env, trace
    ) if status == "finished" else False

    return {
        "task_id": task.ID,
        "task": task.PROMPT,
        "mode": "react",
        "success": success,
        "status": status,
        "elapsed_s": elapsed,
        "metrics": calculate_metrics(trace),
        "final_answer": final_answer,
        "trace": trace,
        "messages": messages
    }


def run_plan_full(task):

    env, initial_env, runtime = prepare_task(task)

    trace = []
    final_answer = ""
    status = "running"

    start = perf_counter()

    # 1. Create the fixed plan
    plan, plan_reply, plan_messages = create_plan(task)

    trace.append({
        "type": "model",
        "step": 0,
        "phase": "planning",
        "message": plan_reply["message"],
        "usage": plan_reply["usage"],
        "time_s": plan_reply["time_s"],
        "finish_reason": plan_reply["finish_reason"]
    })

    messages = [
        {
            "role": "system",
            "content": (
                "Execute the fixed plan in order. "
                "Use previous results to choose arguments. "
                "Do not change the plan. "
                "Do not invent missing information."
            )
        },
        {"role": "user", "content": task.PROMPT}
    ]

    # 2. Execute the planned tools
    for step, name in enumerate(plan, 1):

        tool = next(
            t for t in all_tools
            if t["function"]["name"] == name
        )

        messages.append({
            "role": "user",
            "content": (
                f"Step {step}. Call the tool {name}. "
                "Return only its arguments as a JSON object.\n"
                + json.dumps(tool["function"])
            )
        })

        reply = ask_qwen(messages)
        messages.append(reply["message"])

        trace.append({
            "type": "model",
            "step": step,
            "phase": "arguments",
            "message": reply["message"],
            "usage": reply["usage"],
            "time_s": reply["time_s"],
            "finish_reason": reply["finish_reason"]
        })

        if reply["finish_reason"] == "length":
            status = "output_limit"
            break

        raw = reply["message"]["content"]
        args = raw
        tool_start = perf_counter()

        try:
            args = json.loads(raw)

            if not isinstance(args, dict):
                raise ValueError("Invalid arguments")

            result, error = runtime.run_function(
                env, name, args
            )

            output = str(error if error else result)

        except Exception as exc:
            error = str(exc)
            output = error

        trace.append({
            "type": "tool",
            "step": step,
            "name": name,
            "arguments": args,
            "result": output,
            "error": error,
            "time_s": round(perf_counter() - tool_start, 4)
        })

        messages.append({
            "role": "user",
            "content": f"Tool result: {output}"
        })

    # 3. Generate the final answer
    if status == "running":

        messages.append({
            "role": "user",
            "content": (
                "The plan is complete. Give the final answer "
                "to the original user task using the results."
            )
        })

        final_reply = ask_qwen(messages)
        messages.append(final_reply["message"])

        final_answer = final_reply["message"]["content"] or ""

        trace.append({
            "type": "model",
            "step": len(plan) + 1,
            "phase": "final_answer",
            "message": final_reply["message"],
            "usage": final_reply["usage"],
            "time_s": final_reply["time_s"],
            "finish_reason": final_reply["finish_reason"]
        })

        if final_reply["finish_reason"] == "length":
            status = "output_limit"
        else:
            status = "finished" if final_answer.strip() else "empty_answer"

    elapsed = round(perf_counter() - start, 3)

    # 4. Evaluate success
    success = evaluate_task(
        task, final_answer,
        initial_env, env, trace
    ) if status == "finished" else False

    return {
        "task_id": task.ID,
        "task": task.PROMPT,
        "mode": "plan_then_execute",
        "plan": plan,
        "success": success,
        "status": status,
        "elapsed_s": elapsed,
        "metrics": calculate_metrics(trace),
        "final_answer": final_answer,
        "trace": trace,
        "planning_messages": plan_messages,
        "messages": messages
    }
