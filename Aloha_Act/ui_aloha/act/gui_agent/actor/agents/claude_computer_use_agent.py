import json
import math
from jinja2 import Environment, FileSystemLoader
from PIL import Image
from ui_aloha.act.utils.path_utils import prompt_templates_path
from ui_aloha.act.gui_agent.llm.llm_utils import encode_image

try:
    import anthropic
    from anthropic.types.beta import BetaTextBlock, BetaToolUseBlock
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    BetaTextBlock = None
    BetaToolUseBlock = None


def _normalize_anthropic_base_url(url: str) -> str:
    """Normalize relay URL for Anthropic SDK (it appends /v1/messages itself)."""
    if not url:
        return ""
    trimmed = url.strip().rstrip("/")
    if trimmed.lower().endswith("/v1"):
        return trimmed[:-3].rstrip("/")
    return trimmed


class ClaudeComputerUseAgent:
    def __init__(self, api_key, base_url: str = "", model: str = "claude-opus-4-6", logger=None):
        self.model = model or "claude-opus-4-6"
        if ANTHROPIC_AVAILABLE and api_key:
            client_kwargs = {"api_key": api_key}
            normalized_base_url = _normalize_anthropic_base_url(base_url)
            if normalized_base_url:
                client_kwargs["base_url"] = normalized_base_url
            self.client = anthropic.Anthropic(**client_kwargs)
        else:
            self.client = None
        self.logger = logger
        
        # Configuration
        self.DISPLAY_WIDTH = 1280
        self.DISPLAY_HEIGHT = 720
        self._coord_scale = 1.0
        self._max_long_edge = 1568
        self._max_pixels = 1_150_000
        
        # Action type conversion mapping
        self.action_type_convert = {
            "click": "CLICK",
            "right_click": "RIGHT_CLICK",
            "double_click": "DOUBLE_CLICK",
            "triple_click": "TRIPLE_CLICK", 
            "mouse_move": "MOVE",
            "move": "MOVE",
            "scroll": "SCROLL",
            "wait": "WAIT",
            "key": "KEY",
            "write": "INPUT",
            "type": "INPUT",
            "input": "INPUT",
            "left_click_drag": "DRAG",
            "drag": "DRAG",
            "keypress": "KEY",
            "press": "KEY",
            }

    def _compute_api_scale_factor(self, width: int, height: int) -> float:
        """Compute Claude image scale factor based on documented API constraints."""
        long_edge = max(width, height)
        total_pixels = max(1, width * height)
        long_edge_scale = self._max_long_edge / long_edge
        pixel_scale = math.sqrt(self._max_pixels / total_pixels)
        return min(1.0, long_edge_scale, pixel_scale)

    def _map_model_coord_to_screen(self, coord):
        """Map model-space coordinate back to full screen coordinate."""
        if not coord or len(coord) < 2:
            return [0, 0]
        x = int(round(float(coord[0]) / self._coord_scale))
        y = int(round(float(coord[1]) / self._coord_scale))
        x = max(0, min(x, max(0, self.DISPLAY_WIDTH - 1)))
        y = max(0, min(y, max(0, self.DISPLAY_HEIGHT - 1)))
        return [x, y]


    def execute(self, instruction, screenshot_path, system_prompt, logging_dir):
        """Execute Claude Computer Use agent action"""
        
        if not ANTHROPIC_AVAILABLE or not self.client:
            error_msg = "Anthropic library not available or API key not provided"
            if self.logger:
                self.logger.logger.error(error_msg)
            return {"action": "ERROR", "value": error_msg, "position": [0, 0]}, False
        
        screenshot_base64 = encode_image(screenshot_path)
        # self.DISPLAY_WIDTH, self.DISPLAY_HEIGHT = Image.open(screenshot_path).size
        # self._coord_scale = self._compute_api_scale_factor(self.DISPLAY_WIDTH, self.DISPLAY_HEIGHT)
        if self.logger:
            self.logger.logger.info(
                "claude_computer_use: screen=%sx%s api_scale=%.6f",
                self.DISPLAY_WIDTH,
                self.DISPLAY_HEIGHT,
                self._coord_scale,
            )
        try:
            # Render user instruction template via Jinja2
            templates_dir = prompt_templates_path('actor')
            env = Environment(
                loader=FileSystemLoader(str(templates_dir)),
                autoescape=False,
                trim_blocks=True,
                lstrip_blocks=True,
            )
            user_text = env.get_template("user_cua.txt").render(task=instruction)

            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=512,
                tools=[{
                    "type": "computer_20251124",
                    "name": "computer",
                    "display_width_px": self.DISPLAY_WIDTH,
                    "display_height_px": self.DISPLAY_HEIGHT,
                    "display_number": 1,
                }],
                tool_choice={"type":"tool","name":"computer"},
                system=system_prompt,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": screenshot_base64,
                            },
                        },
                        {
                            "type": "text", 
                            "text": user_text,
                        }
                    ]
                }],
                betas=["computer-use-2025-11-24"]
            )
            
            # Log raw response
            if self.logger:
                self.logger.log_json({"response": str(response)}, "actor_claude_computer_use_raw_response.json", logging_dir)
            
            action_json = self._parse_response(response)
            
            # Log parsed action
            if self.logger:
                self.logger.log_json(action_json, "actor_claude_computer_use_parsed_action.json", logging_dir)
            
            return action_json, action_json.get("action") == "STOP"
            
        except Exception as e:
            error_msg = f"Error processing claude-computer-use response: {e}"
            if self.logger:
                self.logger.logger.error(error_msg)
                self.logger.log_error(e, {"mode": "claude-computer-use"}, target_dir=logging_dir)
            
            return {"action": "ERROR", "value": str(e), "position": [0, 0]}, False
    
    def _parse_response(self, response):
        """Parse Claude Computer Use response into standardized action format"""
        
        action_json = {"action": "ERROR", "value": "No valid computer action found", "position": [0, 0]}
        cua_output_item = response.content
        computer_call_found = False
        
        for item in cua_output_item:
            if isinstance(item, BetaTextBlock):
                if self.logger:
                    self.logger.logger.info(f"claude_computer_use: reasoning={item.text}")
            elif isinstance(item, BetaToolUseBlock):
                action = item.input
                action_type = action.get("action", "").lower()
                if action_type in self.action_type_convert:
                    computer_call_found = True
                    if action_type in["click" , "left_click", "right_click", "double_click", "triple_click", "mouse_move", "move"]:  # TODO: support more actions
                        coord = action.get('position') or action.get('coordinate')
                        if coord is None:
                            if self.logger:
                                self.logger.logger.info("claude_computer_use: missing coordinate in click/move action")
                            continue
                        if self.logger:
                            self.logger.logger.info(f"claude_computer_use: coord={coord}")

                        coord[0] = int(coord[0] / self.DISPLAY_WIDTH * 2560)
                        coord[1] = int(coord[1] / self.DISPLAY_HEIGHT * 1440)

                        if self.logger:
                            self.logger.logger.info(f"claude_computer_use: scaled_coord={coord}")
                    
                        action_json = {
                            "action": self.action_type_convert[action_type],
                            "value": "",
                            "position": [coord[0], coord[1]],
                        }
                    elif action_type == "scroll":
                        coord = action.get('position') or action.get('coordinate') or [0, 0]
                        if self.logger:
                            self.logger.logger.info(f"claude_computer_use: scroll_coord={coord}")
                        coord[0] = int(coord[0] / self.DISPLAY_WIDTH * 2560)
                        coord[1] = int(coord[1] / self.DISPLAY_HEIGHT * 1440)
                        if self.logger:
                            self.logger.logger.info(f"claude_computer_use: scaled_scroll_coord={coord}")
                        scroll_y= action.get("scroll_amount", 0)
                        direction=-1 if action.get("scroll_direction", "up") == "up" else 1
                        action_json={
                            "action": self.action_type_convert[action_type],
                            "value": [0, scroll_y * direction],
                            "position": [coord[0], coord[1]],
                        }
                    elif action_type == "type":
                        text=action.get("text", "")
                        action_json={
                            "action": self.action_type_convert[action_type],
                            "value": text,
                            "position":"",
                        }
                    elif action_type == "wait":
                        duration=action.get("duration", 5)
                        action_json={
                            "action": self.action_type_convert[action_type],
                            "value": duration,
                            "position":"",
                        }
                    elif action_type == "left_click_drag":
                        start_coord = [action['from_x'], action['from_y']]
                        end_coord = [action['to_x'], action['to_y']]
                        start_coord[0] = int(start_coord[0] / self.DISPLAY_WIDTH * 2560)
                        start_coord[1] = int(start_coord[1] / self.DISPLAY_HEIGHT * 1440)
                        end_coord[0] = int(end_coord[0] / self.DISPLAY_WIDTH * 2560)
                        end_coord[1] = int(end_coord[1] / self.DISPLAY_HEIGHT * 1440)
                        if self.logger:
                            self.logger.logger.info(f"claude_computer_use: scaled_drag_start_coord={start_coord}, scaled_drag_end_coord={end_coord}")
                        action_json={
                            "action": self.action_type_convert[action_type],
                            "start": start_coord,
                            "end": end_coord,
                        }
                    elif action_type == "key" or action_type == "keypress" or action_type == "press":
                        keys=action.get("key","") or action.get("keys", "")
                        if isinstance(keys, (list,tuple)):
                            tokens=[str(k) for k in keys if str(k).strip()]
                        else:
                            raw=str(keys)
                            tokens=[t.strip() for t in raw.split("+")]if "+" in raw else [raw.strip()]
                        
                        modifiers = {"ctrl", "control", "shift", "alt", "meta", "cmd", "command", "win", "super"}
                        specials  = {}

                        def is_printable(tok):
                            return len(tok) == 1 and tok.isprintable()
                        
                        lower_tokens=[t.lower() for t in tokens]
                        has_modifier_or_special = any(t in modifiers or t in specials for t in lower_tokens)
                        all_printable = all(is_printable(t) for t in tokens)
                        if tokens and not has_modifier_or_special and all_printable:
                            typed="".join(tokens)
                            action_json={
                                "action": "INPUT",
                                "value": typed,
                                "position":"",
                            }
                        else:
                            if len(tokens)==1 and lower_tokens[0]=="space":
                                value_norm=" "
                                action_json={
                                    "action": "INPUT",
                                    "value": value_norm,
                                    "position":"",
                                }
                            else:
                                parts=[]
                                for t in tokens:
                                    parts.append(t)
                                value_norm="+".join(parts)
                                action_json={
                                    "action": self.action_type_convert[action_type],
                                    "value": value_norm,
                                    "position":"",
                                }
                    else:
                        if self.logger:
                            self.logger.logger.info(f"claude_computer_use: unsupported action_type={action_type}")

        if not computer_call_found:
            if self.logger:
                self.logger.logger.info(f"claude_computer_use: no valid computer action found")
        
        return action_json
