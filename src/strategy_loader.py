# -*- coding: utf-8 -*-
"""
Natural-language Strategy YAML Loader.
Loads all 20 built-in strategies ported from ZhuLinsen/daily_stock_analysis/strategies/.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml


STRATEGIES_DIR = Path(__file__).resolve().parent.parent / "strategies"


@dataclass
class StrategySpec:
    name: str
    display_name: str
    description: str
    category: str = "trend"
    aliases: List[str] = field(default_factory=list)
    instructions: str = ""
    default_priority: int = 50
    market_regimes: List[str] = field(default_factory=list)
    default_active: bool = False
    default_router: bool = False
    core_rules: List[int] = field(default_factory=list)
    required_tools: List[str] = field(default_factory=list)


def load_all_strategies(directory: Optional[Path] = None) -> Dict[str, StrategySpec]:
    target_dir = Path(directory) if directory else STRATEGIES_DIR
    strategies: Dict[str, StrategySpec] = {}
    if not target_dir.exists():
        return strategies

    for path in sorted(target_dir.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            name = str(data.get("name") or path.stem).strip()
            raw_prio = data.get("default_priority", 50)
            try:
                default_priority = int(raw_prio)
            except (TypeError, ValueError):
                default_priority = 50
            spec = StrategySpec(
                name=name,
                display_name=str(data.get("display_name") or name).strip(),
                description=str(data.get("description") or "").strip(),
                category=str(data.get("category") or "trend").strip(),
                aliases=[str(a).strip() for a in (data.get("aliases") or []) if str(a).strip()],
                instructions=str(data.get("instructions") or "").strip(),
                default_priority=default_priority,
                market_regimes=[
                    str(r).strip().lower()
                    for r in (data.get("market_regimes") or [])
                    if str(r).strip()
                ],
                default_active=bool(data.get("default_active", False)),
                default_router=bool(data.get("default_router", False)),
                core_rules=[int(x) for x in (data.get("core_rules") or []) if str(x).isdigit()],
                required_tools=[str(t).strip() for t in (data.get("required_tools") or []) if str(t).strip()],
            )
            strategies[name] = spec
        except Exception:
            continue
    return strategies


def resolve_strategy(query: Optional[str], directory: Optional[Path] = None) -> Optional[StrategySpec]:
    if not query:
        return None
    q = query.strip().lower()
    strategies = load_all_strategies(directory)
    if q in strategies:
        return strategies[q]
    for spec in strategies.values():
        if spec.display_name.lower() == q or q in [a.lower() for a in spec.aliases]:
            return spec
    for spec in strategies.values():
        if q in spec.name.lower() or q in spec.display_name.lower():
            return spec
    return None
