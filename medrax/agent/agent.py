import json
import operator
from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime
from typing import List, Dict, Any, TypedDict, Annotated, Optional

from langgraph.graph import StateGraph, END
from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage
from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import BaseTool

_ = load_dotenv()


class ToolCallLog(TypedDict):
    """
    A TypedDict representing a log entry for a tool call.

    Attributes:
        timestamp (str): The timestamp of when the tool call was made.
        tool_call_id (str): The unique identifier for the tool call.
        name (str): The name of the tool that was called.
        args (Any): The arguments passed to the tool.
        content (str): The content or result of the tool call.
    """

    timestamp: str
    tool_call_id: str
    name: str
    args: Any
    content: str


class AgentState(TypedDict):
    """
    A TypedDict representing the state of an agent.

    Attributes:
        messages (Annotated[List[AnyMessage], operator.add]): A list of messages
            representing the conversation history. The operator.add annotation
            indicates that new messages should be appended to this list.
    """

    messages: Annotated[List[AnyMessage], operator.add]


class Agent:
    """
    A class representing an agent that processes requests and executes tools based on
    language model responses.

    Attributes:
        model (BaseLanguageModel): The language model used for processing.
        tools (Dict[str, BaseTool]): A dictionary of available tools.
        checkpointer (Any): Manages and persists the agent's state.
        system_prompt (str): The system instructions for the agent.
        workflow (StateGraph): The compiled workflow for the agent's processing.
        log_tools (bool): Whether to log tool calls.
        log_path (Path): Path to save tool call logs.
    """

    def __init__(
        self,
        model: BaseLanguageModel,
        tools: List[BaseTool],
        checkpointer: Any = None,
        system_prompt: str = "",
        log_tools: bool = True,
        log_dir: Optional[str] = "logs",
    ):
        """
        Initialize the Agent.

        Args:
            model (BaseLanguageModel): The language model to use.
            tools (List[BaseTool]): A list of available tools.
            checkpointer (Any, optional): State persistence manager. Defaults to None.
            system_prompt (str, optional): System instructions. Defaults to "".
            log_tools (bool, optional): Whether to log tool calls. Defaults to True.
            log_dir (str, optional): Directory to save logs. Defaults to 'logs'.
        """
        self.system_prompt = system_prompt
        self.log_tools = log_tools

        if self.log_tools:
            self.log_path = Path(log_dir or "logs")
            self.log_path.mkdir(exist_ok=True)

        # Define the agent workflow
        workflow = StateGraph(AgentState)
        workflow.add_node("process", self.process_request)
        workflow.add_node("execute", self.execute_tools)
        workflow.add_conditional_edges(
            "process", self.has_tool_calls, {True: "execute", False: END}
        )
        workflow.add_edge("execute", "process")
        workflow.set_entry_point("process")

        self.workflow = workflow.compile(checkpointer=checkpointer)
        self.tools = {t.name: t for t in tools}
        self.raw_model = model
        self.model = model.bind_tools(tools)

    def process_request(self, state: AgentState) -> Dict[str, List[AnyMessage]]:
        """
        Process the request using the language model.

        Args:
            state (AgentState): The current state of the agent.

        Returns:
            Dict[str, List[AnyMessage]]: A dictionary containing the model's response.
        """
        import os
        import time
        import random
        from langchain_core.messages import HumanMessage

        messages = list(state["messages"])
        if self.system_prompt:
            messages = [SystemMessage(content=self.system_prompt)] + messages

        # Count how many tool-calling turns have already been executed
        tool_turns = sum(1 for m in state["messages"] if getattr(m, "tool_calls", None))

        # Smart Rate Pacer with Random Jitter for Cloud Gemini API (~10 RPM safe pacing, prevents bot/abuse flags)
        # Note: When local GPU tools run (~7-10s), elapsed >= target_interval naturally so 0s is wasted!
        base_url_env = (os.getenv("OPENAI_BASE_URL") or "").lower()
        is_local = any(k in base_url_env for k in ["localhost", "127.0.0.1"])
        if not is_local and (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            target_interval = 5.2 + random.uniform(0.4, 1.4)
            last_ts = getattr(self, "_last_api_call_ts", 0.0)
            elapsed = time.time() - last_ts
            if elapsed < target_interval:
                time.sleep(target_interval - elapsed)
            self._last_api_call_ts = time.time()

        # On the final synthesis turn (after 2 tool-calling rounds), invoke raw_model WITHOUT tools bound
        # using a clean [SystemMessage, HumanMessage] payload (original prompt+images + tool findings).
        # This prevents the LLM from emitting a 3rd tool call that would be cut off with empty text,
        # while staying 100% compatible with Gemini/OpenAI/Ollama message validation rules.
        if tool_turns >= 2 and getattr(self, "raw_model", None) is not None:
            tool_findings = []
            for m in state["messages"]:
                if m.__class__.__name__ == "ToolMessage" and getattr(m, "content", None):
                    t_name = getattr(m, "name", "tool")
                    tool_findings.append(f"[{t_name}]: {str(m.content)[:1500]}")

            first_human = next((m for m in state["messages"] if m.__class__.__name__ == "HumanMessage"), None)
            synth_suffix = (
                "\n\n--- Radiology Tool Findings (Gathered from Previous Turns) ---\n"
                + ("\n".join(tool_findings) if tool_findings else "No tool findings returned.")
                + "\n\nYou have completed tool inspection. Do NOT request any further tools. "
                "Critically weigh your direct visual inspection of the chest radiograph(s) against the tool outputs "
                "(remember smaller automated tools can occasionally produce false positives or misses), "
                "state your concise clinical reasoning, and conclude explicitly with 'Answer: X' (where X is A, B, C, D, E, or F)."
            )

            if first_human is not None and isinstance(first_human.content, list):
                synth_content = list(first_human.content) + [{"type": "text", "text": synth_suffix}]
                synth_msg = HumanMessage(content=synth_content)
            elif first_human is not None:
                synth_msg = HumanMessage(content=f"{first_human.content}{synth_suffix}")
            else:
                synth_msg = HumanMessage(content=synth_suffix)

            synth_messages = ([SystemMessage(content=self.system_prompt)] if self.system_prompt else []) + [synth_msg]
            response = self.raw_model.invoke(synth_messages)
            return {"messages": [response]}

        response = self.model.invoke(messages)
        return {"messages": [response]}

    def has_tool_calls(self, state: AgentState) -> bool:
        """
        Check if the response contains any tool calls.

        Args:
            state (AgentState): The current state of the agent.

        Returns:
            bool: True if tool calls exist, False otherwise.
        """
        # Count tool-calling turns (not individual parallel ToolMessages!)
        tool_turns = sum(1 for m in state["messages"][:-1] if getattr(m, "tool_calls", None))
        if tool_turns >= 2:
            return False
        response = state["messages"][-1]
        return bool(getattr(response, "tool_calls", None)) and len(response.tool_calls) > 0

    def execute_tools(self, state: AgentState) -> Dict[str, List[ToolMessage]]:
        """
        Execute tool calls from the model's response.

        Args:
            state (AgentState): The current state of the agent.

        Returns:
            Dict[str, List[ToolMessage]]: A dictionary containing tool execution results.
        """
        import os
        from pathlib import Path

        def sanitize_path(p: str) -> str:
            if not isinstance(p, str):
                return p
            clean = p.replace("file://", "").strip()
            if os.path.exists(clean):
                return clean
            # First check exact current case images mapping
            case_images = getattr(self, "current_case_images", {})
            fname = Path(clean).name
            if fname in case_images:
                return case_images[fname]
            if clean in case_images:
                return case_images[clean]
            # Fallback to BENCHMARK_DATA_DIR / figures
            bench_dir = os.getenv("BENCHMARK_DATA_DIR", "")
            if bench_dir:
                cand = Path(bench_dir) / "figures" / clean
                if cand.exists():
                    return str(cand)
            return clean

        tool_calls = state["messages"][-1].tool_calls
        results = []

        for call in tool_calls:
            # Auto-sanitize image arguments if LLM passes relative path, file://, or string instead of list
            args = dict(call.get("args", {}))
            if "image_path" in args and isinstance(args["image_path"], str):
                args["image_path"] = sanitize_path(args["image_path"])
            if "image_paths" in args:
                if isinstance(args["image_paths"], str):
                    args["image_paths"] = [sanitize_path(args["image_paths"])]
                elif isinstance(args["image_paths"], list):
                    args["image_paths"] = [sanitize_path(p) for p in args["image_paths"]]

            print(f"Executing tool: {{'name': '{call['name']}', 'args': {args}}}")
            if call["name"] not in self.tools:
                print("\n....invalid tool....")
                result = "invalid tool, please retry"
            else:
                result = self.tools[call["name"]].invoke(args)

            results.append(
                ToolMessage(
                    tool_call_id=str(call.get("id") or f"call_{call['name']}"),
                    name=call["name"],
                    args=args,
                    content=str(result)[:2500],
                )
            )

        self._save_tool_calls(results)
        print("Returning to model processing!")

        return {"messages": results}

    def _save_tool_calls(self, tool_calls: List[ToolMessage]) -> None:
        """
        Save tool calls to a JSON file with timestamp-based naming.

        Args:
            tool_calls (List[ToolMessage]): List of tool calls to save.
        """
        if not self.log_tools:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.log_path / f"tool_calls_{timestamp}.json"

        logs: List[ToolCallLog] = []
        for call in tool_calls:
            log_entry = {
                "tool_call_id": call.tool_call_id,
                "name": call.name,
                "args": call.args,
                "content": call.content,
                "timestamp": datetime.now().isoformat(),
            }
            logs.append(log_entry)

        with open(filename, "w") as f:
            json.dump(logs, f, indent=4)
