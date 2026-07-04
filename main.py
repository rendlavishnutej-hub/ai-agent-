#!/usr/bin/env python3
"""
Research Matching Chatbot - CLI entry point.

Usage:
    python main.py

On startup, choose Student Mode or Professor Mode. Type 'exit' or 'quit' to
leave, or 'switch' to change modes (starts a fresh conversation).
"""
import sys

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

import config
from agent.router import ResearchMatchingAgent
from db.chroma_setup import build_or_load_collection

console = Console()


def print_banner():
    console.print(
        Panel.fit(
            "[bold cyan]Research Matching Chatbot[/bold cyan]\n"
            "Connecting students with faculty guides, and professors with trends & collaborators.",
            border_style="cyan",
        )
    )


def choose_mode() -> str:
    mode = Prompt.ask(
        "\n[bold]Which mode would you like to use?[/bold]",
        choices=["student", "professor"],
        default="student",
    )
    return mode


def check_env_warnings():
    warnings = config.missing_keys_report()
    if warnings:
        console.print("[yellow]Startup warnings:[/yellow]")
        for w in warnings:
            console.print(f"  - {w}")
        console.print()


def ensure_faculty_db():
    with console.status("[cyan]Loading faculty profile database...[/cyan]"):
        collection = build_or_load_collection(force_rebuild=False)
    console.print(f"[green]Faculty database ready ({collection.count()} profiles loaded).[/green]\n")


def run_session(mode: str):
    try:
        agent = ResearchMatchingAgent(mode)
    except RuntimeError as e:
        console.print(f"[bold red]Cannot start agent:[/bold red] {e}")
        sys.exit(1)

    console.print(
        f"[bold green]{mode.title()} Mode active.[/bold green] "
        "Type your question, 'switch' to change modes, or 'exit' to quit.\n"
    )

    while True:
        try:
            user_input = Prompt.ask("[bold blue]You[/bold blue]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            return "quit"

        stripped = user_input.strip().lower()
        if stripped in ("exit", "quit"):
            console.print("[dim]Goodbye![/dim]")
            return "quit"
        if stripped == "switch":
            return "switch"
        if not user_input.strip():
            continue

        with console.status("[cyan]Thinking...[/cyan]"):
            try:
                reply = agent.send(user_input)
            except Exception as e:
                console.print(f"[bold red]Error:[/bold red] {e}")
                continue

        console.print(Panel(reply, title="Assistant", border_style="green", title_align="left"))


def main():
    print_banner()
    check_env_warnings()
    ensure_faculty_db()

    mode = choose_mode()
    while True:
        outcome = run_session(mode)
        if outcome == "quit":
            break
        elif outcome == "switch":
            mode = choose_mode()


if __name__ == "__main__":
    main()
