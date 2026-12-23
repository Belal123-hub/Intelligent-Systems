def run_react_checked(task):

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
            and step <= MAX_MODEL_CALLS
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
            status = "max_tools"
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


        if tool_count >= MAX_TOOL_CALLS:
            status = "max_tools"
            break

    if status in ("limit_reached", "max_tools"):
        if status == "limit_reached":
            status = "max_calls"

        final_answer = f"Stopped: {status}."

        messages.append({
            "role": "assistant",
            "content": final_answer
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
