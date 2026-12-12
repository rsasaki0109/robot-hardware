# SPDX-License-Identifier: Apache-2.0
"""Render electrical.yaml as a Mermaid diagram (GitHub renders it natively)."""

from __future__ import annotations


def mermaid(e: dict, catalog) -> str:
    lines = ["flowchart LR"]
    bat = e.get("battery") or e["supply"]
    lines.append(f'  {bat}["{catalog[bat].name}"]')
    for rail_name, rail in e["rails"].items():
        src = bat if rail["source"] == "battery" else rail["source"]
        prev = src
        for p in rail.get("protection", []):
            lines.append(f'  {p}["{catalog[p].name}"]')
            lines.append(f"  {prev} --> {p}")
            prev = p
        rail_node = f"rail_{rail_name}"
        lines.append(f'  {rail_node}(("{rail_name}"))')
        lines.append(f"  {prev} --> {rail_node}")
        for load in rail["loads"]:
            nid = load["item"]
            qty = load.get("qty", 1)
            label = catalog[nid].name + (f" x{qty}" if qty > 1 else "")
            lines.append(f'  {nid}["{label}"]')
            lines.append(f"  {rail_node} --> {nid}")
    for bus in e.get("buses", {}).values():
        master = bus["master"]
        lines.append(f'  {master}["{catalog[master].name}"]')
        if "host" in bus:
            lines.append(f"  {bus['host']} -- {bus.get('host_link', 'link')} --> {master}")
        for dev in bus.get("devices", []):
            lines.append(f"  {master} -. {bus['type']} .-> {dev}")
    return "\n".join(dict.fromkeys(lines)) + "\n"
