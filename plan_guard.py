def execute_checked_step(
    runtime, env, planned_tool, requested_tool, args
):

    if requested_tool != planned_tool:
        return None, "wrong_tool_rejected"

    return runtime.run_function(
        env, planned_tool, args
    )
