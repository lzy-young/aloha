import os
import json
from typing import Dict, List

from ui_aloha.act.gui_agent.actor.ui_aloha_actor import AlohaActor
from ui_aloha.act.gui_agent.planner.ui_aloha_planner import AlohaPlanner
from ui_aloha.act.gui_agent.vector_db.experience_table import ExperienceTable
from ui_aloha.act.gui_agent.planner.observer import Observer
from ui_aloha.act.gui_agent.planner.trajectory_manager import TrajectoryManager
from ui_aloha.act.utils.visualize_utils import plot_action_vis
from ui_aloha.act.utils.app_utils import save_screenshot

def ui_aloha_loop(
    experience_table: ExperienceTable,
    observer: Observer | None,
    planner: AlohaPlanner,
    actor: AlohaActor,
    task_id: str,
    query: str,
    screenshot: str,
    action_history: List[Dict] | List[str],
    trace_name: str = "default_trace",
    mode: str | None = None,
    log_dir: str = "./logs",
) -> Dict:
    """Run one iteration of the Aloha loop (plan → act).

    Args:
        trajectory_manager: Provides teach-mode in-context trajectory.
        planner: The planner component that produces plan JSON.
        actor: The actor component that produces an action.
        task_id: Task/session identifier.
        query: Natural language instruction.
        screenshot: Base64-encoded screenshot string.
        action_history: Prior actions or messages for context.
        trace_name: Named trajectory for teach-mode examples.
        mode: Desired actor backend (e.g., "oai-operator").
        log_dir: Output directory for logs.

    Returns:
        Dict containing action, plan details, current step, and completion flag.
    """

    # Save screenshot
    screenshot_path = save_screenshot(screenshot, log_dir)

    # Get guidance trajectory (teach-mode in-context)
    guidance_trajectories = experience_table.query_experience(query)

    # Infer observation and subtask before planning
    observation_hint = ""
    inferred_subtask = ""
    if observer is not None:
        observer_result = observer(
            task=query,
            screenshot_path=screenshot_path,
            action_history=action_history,
            logging_dir=log_dir,
        )
        observation_hint = observer_result.get("Observation", "")
        inferred_subtask = observer_result.get("Subtask", "")

        observer_path = os.path.join(log_dir, "observation_subtask.json")
        with open(observer_path, "w") as f:
            json.dump(observer_result, f, ensure_ascii=False, indent=4)

    # Retrieve relevant skills for the current task
    retrieved_skills = experience_table.retrieve_skill(query)
    skill_guidance = ""
    if retrieved_skills:
        formatted_skills = []
        for idx, skill in enumerate(retrieved_skills, start=1):
            goal = skill.get("goal", "")
            subgoals = skill.get("subgoals", [])
            hints = skill.get("hints", [])
            subgoal_text = "; ".join(subgoals) if isinstance(subgoals, list) else str(subgoals)
            hint_text = "; ".join(hints) if isinstance(hints, list) else str(hints)
            formatted_skills.append(
                "\n".join(
                    [
                        f"Skill {idx}: {skill.get('skill_name', 'unknown')}",
                        f"Goal: {goal}",
                        f"Subgoals: {subgoal_text}",
                        f"Hints: {hint_text}",
                    ]
                )
            )
        skill_guidance = "\n\n".join(formatted_skills)

    # Retrieve action examples using observation + subtask
    action_examples = []
    if observation_hint or inferred_subtask:
        action_examples = experience_table.retrieve_action_examples(
            query=query,
            observation=observation_hint,
            subtask=inferred_subtask,
        )
    action_example_text = ""
    if action_examples:
        formatted_examples = []
        for idx, example in enumerate(action_examples, start=1):
            formatted_examples.append(
                "\n".join(
                    [
                        f"Example {idx}",
                        f"Observation: {example.get('observation', '')}",
                        f"Action: {example.get('action', '')}",
                    ]
                )
            )
        action_example_text = "\n\n".join(formatted_examples)
    
    # Save planning inputs to log folder
    planning_path = os.path.join(log_dir, "planning_guidance_trajectory.json")
    with open(planning_path, "w") as f:
        json.dump(
            {
                "guidance_trajectory": guidance_trajectories,
                "retrieved_skills": retrieved_skills,
                "observation_hint": observation_hint,
                "inferred_subtask": inferred_subtask,
                "action_examples": action_examples,
            },
            f,
            ensure_ascii=False,
            indent=4,
        )

    # Generate plan using AlohaPlanner
    planning = planner(
        task=query,
        guidance_trajectory=guidance_trajectories,
        screenshot_path=screenshot_path,
        action_history=action_history,
        skill_guidance=skill_guidance,
        observation_hint=observation_hint,
        inferred_subtask=inferred_subtask,
        action_examples=action_example_text,
        logging_dir=log_dir,
    )

    planning_path = os.path.join(log_dir, "planning.json")
    with open(planning_path, "w") as f:
        json.dump(planning, f, ensure_ascii=False, indent=4)
    
    # Extract planner output fields
    planning_observation = planning.get('Observation', '')
    planning_next_action = planning.get('Action', '')
    planning_reasoning = planning.get('Reasoning', '')
    curr_traj_step = planning.get('Current Step', 1)
    curr_traj_step_explanation = planning.get('Current Step Explanation', '')

    # Resolve actor mode: request payload first, then configured actor model.
    incoming_mode = (mode or "").lower()
    def _map_mode_to_actor(m: str) -> str:
        if m in {"oai-operator", "claude-computer-use", "ui-tars"}:
            return m
        return "oai-operator"
    configured_mode = getattr(actor, "model", "oai-operator")
    actor_mode = _map_mode_to_actor(incoming_mode) if incoming_mode else _map_mode_to_actor(configured_mode)

    # Generate action using Actor
    action, complete_flag = actor(
        mode=actor_mode,
        messages=planning,
        screenshot_path=screenshot_path,
        logging_dir=log_dir,
    )
    
    # Save action to log folder
    action_path = os.path.join(log_dir, f"actor_{actor_mode}.json")
    with open(action_path, "w") as f:
        json.dump(action, f, ensure_ascii=False, indent=4)

    # Draw action coord on screenshot
    action_vis_path = os.path.join(log_dir, f"actor_{actor_mode}_visualization.png")
    plot_action_vis(action, screenshot_path, action_vis_path)


    # Provide plan details for client visualization
    plan_details = {
        "step_info": curr_traj_step_explanation,
        "observation": planning_observation,
        "reasoning": planning_reasoning,
        "action": planning_next_action
    }

    # Return a dictionary with all the output values
    return {
        "action": action,
        "plan_details": plan_details,
        "curr_traj_step": curr_traj_step,
        "complete_flag": complete_flag,
    }
