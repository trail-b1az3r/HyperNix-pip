"""countertop — multi-turn chat session workspace.

A countertop is where you keep the dishes you're actively working
with.  The :class:`Countertop` class is the same idea for chat:

* keeps a system message + the running list of user / assistant
  turns,
* knows the chat template to use (resolved automatically from the
  oven's repo id, overridable),
* generates a reply each time you call :meth:`Countertop.say`,
* trims the oldest turns when the conversation outgrows
  ``max_history_tokens``,
* persists to / loads from JSON so you can pick up a session in a
  new process.

Quick start::

    from hypernix.neo_oven import preheat
    from hypernix.countertop import Countertop

    oven = preheat("hyper-nix.2")
    chat = Countertop(oven, system="You are a helpful chef.")

    print(chat.say("How do I dice an onion?"))
    print(chat.say("And how about a shallot?"))

    chat.save("session.json")

Streaming::

    from hypernix.bell import stdout_bell
    chat = Countertop(oven, system="…", bell=stdout_bell())
    chat.say("explain transformers in 3 sentences")  # tokens stream live

Together with :mod:`hypernix.cookbook` and :mod:`hypernix.menu`,
this is the headline v0.51 chat surface.
"""
from __future__ import annotations

import copy
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hypernix.chat import cookbook as _cookbook
from hypernix.chat.cookbook import ChatTemplate
from hypernix.chat.flour import Flour
from hypernix.timing.bell import Bell


def interactive_cli(use_rich: bool = True) -> int:
    """Interactive TUI/CLI menu for all HyperNix operations.

    Args:
        use_rich: If True, use rich-based TUI. Otherwise use simple text menu.

    Returns:
        Exit code (0 for success, non-zero for error/exit)
    """
    try:
        return _menu(use_rich)
    except EOFError:
        # Ctrl-D, or stdin closed, at a prompt: that is leaving the menu.
        print(file=sys.stderr)
        return 0
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130


def _menu(use_rich: bool) -> int:
    if use_rich:
        try:
            from rich.console import Console
            from rich.panel import Panel
            from rich.prompt import Prompt
            from rich.table import Table
            
            console = Console()
            
            while True:
                table = Table(title="Main Menu", show_header=False, box=None)
                table.add_column("Option", style="cyan")
                table.add_column("Description", style="white")
                
                table.add_row("1", "Download Model")
                table.add_row("2", "Convert to GGUF")
                table.add_row("3", "Quantize Model")
                table.add_row("4", "Train Model")
                table.add_row("5", "Chat")
                table.add_row("6", "ASR/TTS Pipeline")
                table.add_row("7", "AI Assistant")
                table.add_row("8", "Web UI")
                table.add_row("9", "System Info")
                table.add_row("q", "Quit")
                
                console.print(Panel.fit(table, title="[bold blue]HyperNix Interactive CLI[/bold blue]"))
                
                choice = Prompt.ask("Select option", choices=["1", "2", "3", "4", "5", "6", "7", "8", "9", "q"])
                
                if choice == "q":
                    console.print("[green]Goodbye![/green]")
                    return 0
                elif choice == "1":
                    console.print("[yellow]Model download - use: hypernix download --help[/yellow]")
                elif choice == "2":
                    console.print("[yellow]Convert - use: hypernix convert --help[/yellow]")
                elif choice == "3":
                    console.print("[yellow]Quantize - use: hypernix quantize --help[/yellow]")
                elif choice == "4":
                    console.print("[yellow]Train - use: hypernix train --help[/yellow]")
                elif choice == "5":
                    console.print("[yellow]Chat - use: hypernix chat --help[/yellow]")
                elif choice == "6":
                    console.print("[yellow]Pipeline - use: hypernix pipeline --help[/yellow]")
                elif choice == "7":
                    console.print("[yellow]Assistant - use: hypernix assistant --help[/yellow]")
                elif choice == "8":
                    console.print("[yellow]Web UI - not available in this build[/yellow]")
                elif choice == "9":
                    console.print("[yellow]Info - use: hypernix info[/yellow]")
                    
        except ImportError:
            # Rich failed to import, so there is no Console to print with.
            print("Rich not installed. Falling back to simple mode.", file=sys.stderr)
            return _simple_cli()
    else:
        return _simple_cli()
    
    return 0


def _simple_cli() -> int:
    """Simple text-based interactive menu."""
    print("=" * 50)
    print("HyperNix Interactive CLI (Simple Mode)")
    print("=" * 50)
    
    while True:
        print("\nOptions:")
        print("  1. Download Model")
        print("  2. Convert to GGUF")
        print("  3. Quantize Model")
        print("  4. Train Model")
        print("  5. Chat")
        print("  6. ASR/TTS Pipeline")
        print("  7. AI Assistant")
        print("  8. Web UI")
        print("  9. System Info")
        print("  q. Quit")
        
        choice = input("\nSelect option: ").strip().lower()
        
        if choice == "q":
            print("Goodbye!")
            return 0
        elif choice in ("1", "2", "3", "4", "5", "6", "7", "8", "9"):
            commands = {
                "1": "hypernix download --help",
                "2": "hypernix convert --help",
                "3": "hypernix quantize --help",
                "4": "hypernix train --help",
                "5": "hypernix chat --help",
                "6": "hypernix pipeline --help",
                "7": "hypernix assistant --help",
                "9": "hypernix info",
            }
            if choice == "8":
                print("\nWeb UI is not available in this build.")
            else:
                print(f"\nRun: {commands[choice]}")
        else:
            print("Invalid option. Try again.")
    
    return 0


@dataclass
class Countertop:
    """A persistent multi-turn chat session bound to an oven.

    Args:
        oven: An object exposing ``.chat(messages, **kwargs) -> str``
            (e.g. :class:`hypernix.old_oven.CodeOven`).
        system: Optional system prompt prepended on the first turn.
            ``None`` means no system message.
        template: Chat template name or :class:`ChatTemplate`
            instance.  When ``None`` it's auto-resolved from
            ``oven.repo_id`` via :func:`hypernix.cookbook.for_model`.
        max_history_tokens: When the running transcript exceeds this
            many *characters* (a cheap proxy for tokens), the oldest
            user / assistant pair is dropped.  ``None`` disables
            trimming.
        bell: Optional :class:`hypernix.bell.Bell` for streaming
            output.  If set, :meth:`say` streams through it.
        flour: Optional :class:`hypernix.flour.Flour` chat-quality
            processor.  When set, every reply is cleaned via
            :meth:`Flour.clean_reply` (strip role-leak / stop
            markers).  When ``bell`` is also set, the same flour is
            attached to the bell so logits are processed during
            generation as well.
        sampling: Default sampling kwargs forwarded to ``oven.chat``.
    """

    oven: Any
    system: str | None = None
    template: str | ChatTemplate | None = None
    max_history_tokens: int | None = None
    bell: Bell | None = None
    flour: Flour | None = None
    t1_key: str | None = None
    keymaster: Any = None
    gatekeeper: Any = None
    sampling: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Resolve template lazily on first use; here we just normalise.
        if isinstance(self.template, str):
            self.template = _cookbook.COOKBOOK.get(self.template)
        # Hand the flour to the bell so logits are processed during
        # streamed generation too.
        if self.flour is not None and self.bell is not None and self.bell.flour is None:
            self.bell.flour = self.flour
        self._t1_meta = None
        if self.t1_key:
            self.authenticate_t1(self.t1_key)

    def authenticate_t1(self, t1_key: str) -> Any:
        """Authenticate and bind a T1 API key to this Countertop session."""
        from hypernix.security.gatekeeper import Gatekeeper
        from hypernix.security.keymaster import Keymaster

        if self.keymaster is None:
            self.keymaster = Keymaster()
        if self.gatekeeper is None:
            self.gatekeeper = Gatekeeper(keymaster=self.keymaster)

        self.t1_key = t1_key
        self._t1_meta = self.gatekeeper.authenticate(t1_key)
        return self._t1_meta

    @property
    def t1_meta(self) -> Any | None:
        """Return the authenticated T1 key metadata, if bound."""
        return getattr(self, "_t1_meta", None)

    def t1_stats(self) -> dict[str, Any]:
        """Return Gatekeeper usage statistics for the bound T1 key."""
        meta = self.t1_meta
        if meta and self.gatekeeper:
            return self.gatekeeper.get_stats(meta.key_id)
        return {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def say(
        self,
        user: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> str:
        """Append ``user`` to the transcript, generate a reply, append
        the reply, return it."""
        meta = getattr(self, "_t1_meta", None)
        if meta and self.gatekeeper:
            est_tokens = len(user) // 4 + 10
            self.gatekeeper.check_quota(
                meta.key_id,
                endpoint="/chat",
                tokens_requested=est_tokens,
            )

        self.history.append({"role": "user", "content": user})
        self._trim()
        kwargs: dict[str, Any] = dict(self.sampling)
        for k, v in (
            ("max_new_tokens", max_new_tokens),
            ("temperature", temperature),
            ("top_k", top_k),
            ("top_p", top_p),
            ("seed", seed),
        ):
            if v is not None:
                kwargs[k] = v

        messages = self._messages_with_system()
        if self.bell is not None:
            reply = self.bell.stream_chat(self.oven, messages, **kwargs)
        else:
            reply = self.oven.chat(messages, **kwargs)
        # Strip a single trailing newline that some templates leave on.
        reply = reply.rstrip("\n")
        if self.flour is not None:
            reply = self.flour.clean_reply(reply)
        self.history.append({"role": "assistant", "content": reply})

        if meta and self.gatekeeper:
            used_tokens = (len(user) + len(reply)) // 4 + 1
            model_name = str(getattr(self.oven, "repo_id", "hypernix-t1"))
            self.gatekeeper.record_usage(
                meta.key_id,
                endpoint="/chat",
                model=model_name,
                tokens_used=used_tokens,
            )

        return reply

    def reset(self) -> None:
        """Clear the running transcript (keeps ``system`` and config)."""
        self.history = []

    def messages(self) -> list[dict[str, str]]:
        """Return the full message list including the system prompt
        (if any) — handy for handing to a different runner."""
        return self._messages_with_system()

    def render(self, *, add_generation_prompt: bool = True) -> str:
        """Render the current transcript through the chat template
        without generating anything.  Useful for debugging the prompt
        you're about to send."""
        tmpl = self._template()
        return tmpl.apply(
            self._messages_with_system(),
            add_generation_prompt=add_generation_prompt,
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "system": self.system,
            "history": self.history,
            "template": self._template_name(),
            "max_history_tokens": self.max_history_tokens,
            "sampling": self.sampling,
        }
        p.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return p

    @classmethod
    def load(cls, path: Path | str, oven: Any) -> Countertop:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        ct = cls(
            oven=oven,
            system=data.get("system"),
            template=data.get("template"),
            max_history_tokens=data.get("max_history_tokens"),
            sampling=data.get("sampling") or {},
        )
        ct.history = list(data.get("history") or [])
        return ct

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _template(self) -> ChatTemplate:
        if isinstance(self.template, ChatTemplate):
            return self.template
        repo = getattr(self.oven, "repo_id", "") or ""
        tmpl = _cookbook.for_model(str(repo))
        self.template = tmpl
        return tmpl

    def _template_name(self) -> str | None:
        if isinstance(self.template, ChatTemplate):
            return self.template.name
        if isinstance(self.template, str):
            return self.template
        return None

    def _messages_with_system(self) -> list[dict[str, str]]:
        msgs = list(self.history)
        if self.system:
            msgs = [{"role": "system", "content": self.system}, *msgs]
        return copy.deepcopy(msgs)

    def _trim(self) -> None:
        """Drop the oldest user/assistant pair while the rendered
        transcript exceeds ``max_history_tokens`` characters.

        Patch (0.51.1): never drop below 1 history element so the
        most-recently-appended user turn always survives, even when
        the budget is smaller than a single rendered turn.
        """
        if not self.max_history_tokens:
            return
        while len(self.history) > 1:
            rendered = self._template().apply(
                self._messages_with_system(),
                add_generation_prompt=True,
            )
            if len(rendered) <= self.max_history_tokens:
                return
            # Drop the oldest non-system pair, but stop when only the
            # most recent message remains.  Cap the drop count so the
            # final element (always the freshly-appended user turn in
            # ``say``) is preserved.
            drop = min(2, len(self.history) - 1)
            del self.history[:drop]


# ---------------------------------------------------------------------------
# Convenience constructor
# ---------------------------------------------------------------------------

def countertop(
    oven: Any,
    *,
    system: str | None = None,
    persona: str | None = None,
    template: str | ChatTemplate | None = None,
    max_history_tokens: int | None = None,
    bell: Bell | None = None,
    flour: Flour | None = None,
    t1_key: str | None = None,
    keymaster: Any = None,
    gatekeeper: Any = None,
    **sampling: Any,
) -> Countertop:
    """Build a :class:`Countertop`.

    ``persona`` is a shortcut for picking a system prompt by name from
    :data:`hypernix.menu.MENU` — equivalent to passing
    ``system=MENU.get(persona)`` but avoids the import dance at the
    call site. Pass ``t1_key`` to enforce Gatekeeper quotas and track
    usage for T1 API keys.
    """
    if persona is not None:
        if system is not None:
            raise ValueError("pass exactly one of system= or persona=")
        from hypernix.chat.menu import MENU
        system = MENU.get(persona)
    return Countertop(
        oven=oven,
        system=system,
        template=template,
        max_history_tokens=max_history_tokens,
        bell=bell,
        flour=flour,
        t1_key=t1_key,
        keymaster=keymaster,
        gatekeeper=gatekeeper,
        sampling=sampling,
    )


__all__ = ["Countertop", "countertop"]
