"""Destructive + reversible: asks for confirmation, moves to the assistant's trash, pushes an undo."""
import shutil
import time
from pathlib import Path


def handler(parameters, confirm_gate, undo_stack, config):
    p = Path(str(parameters.get("path", ""))).expanduser()
    try:
        p = p.resolve(strict=True)
    except (OSError, RuntimeError):
        return f"Error: '{parameters.get('path')}' does not exist."
    home = Path.home().resolve()
    if p == home or home not in p.parents:
        return "Error: I only delete items inside your home folder."
    kind = "folder" if p.is_dir() else "file"
    if not confirm_gate.request(f"Delete the {kind} '{p.name}'?", str(p)):
        return "The user declined; nothing was deleted."
    trash = Path(config.data_dir) / "trash"
    trash.mkdir(parents=True, exist_ok=True)
    dest = trash / f"{int(time.time())}_{p.name}"
    shutil.move(str(p), str(dest))

    def restore():
        shutil.move(str(dest), str(p))

    undo_stack.push(f"delete {p.name}", restore)
    return f"Moved '{p.name}' to the assistant's trash. The user can say undo to restore it."


TOOL = {
    "name": "delete_file",
    "description": "Delete a file or folder inside the user's home directory. Asks the user to confirm first; "
                   "the item goes to a trash folder and can be restored with undo.",
    "brief": "Delete a file or folder (asks confirmation).",
    "tier": "extra",
    "parameters": {"type": "object",
                   "properties": {"path": {"type": "string", "description": "Full path of the file or folder"}},
                   "required": ["path"]},
    "handler": handler,
}
