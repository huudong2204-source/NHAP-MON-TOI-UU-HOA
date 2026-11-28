"""Execute notebooks/optimization_experiments.ipynb cleanly and embed real outputs/tables/PNGs."""

from __future__ import annotations

import argparse
import ast
import base64
import contextlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


class _NotebookImage:
    def __init__(self, filename: str, width: int | None = None) -> None:
        self.filename = filename
        self.width = width


def _object_to_display_output(obj: Any, output_type: str = "display_data", exec_count: int | None = None) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    if isinstance(obj, _NotebookImage):
        b64 = base64.b64encode(Path(obj.filename).read_bytes()).decode("ascii")
        data["image/png"] = b64
        data["text/plain"] = [f"<Image: {Path(obj.filename).name}>"]
    elif isinstance(obj, pd.DataFrame):
        data["text/html"] = [obj.to_html(max_rows=30, max_cols=20)]
        data["text/plain"] = [obj.to_string()]
    else:
        data["text/plain"] = [repr(obj)]

    out: Dict[str, Any] = {"output_type": output_type, "data": data, "metadata": {}}
    if output_type == "execute_result":
        out["execution_count"] = exec_count
    return out


def execute_notebook(nb_path: Path, repo_root: Path, results_dir: Path, figures_dir: Path, out_path: Path) -> None:
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Shared namespace across cells
    ns: Dict[str, Any] = {"__name__": "__main__"}
    exec_counter = 0

    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        exec_counter += 1
        src = "".join(cell["source"])
        # Allow redirecting results/figures paths cleanly during sandboxed build without mutating source
        exec_src = src
        if results_dir != (repo_root / "results"):
            exec_src = exec_src.replace('REPO_ROOT / "results"', f'Path(r"{results_dir}")')
        if figures_dir != (repo_root / "figures"):
            exec_src = exec_src.replace('REPO_ROOT / "figures"', f'Path(r"{figures_dir}")')

        outputs: List[Dict[str, Any]] = []

        def _display(*objs: Any) -> None:
            for o in objs:
                outputs.append(_object_to_display_output(o, output_type="display_data"))

        ns["display"] = _display
        ns["Image"] = _NotebookImage

        # Patch IPython.display import cleanly so display/Image use our capture hooks
        exec_src = exec_src.replace("from IPython.display import Image, display", "# display & Image provided by executor")
        exec_src = exec_src.replace('Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()', f'Path(r"{repo_root}")')

        buf = io.StringIO()
        tree = ast.parse(exec_src, mode="exec")
        last_expr = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_expr = tree.body.pop()

        with contextlib.redirect_stdout(buf):
            if tree.body:
                exec(compile(tree, filename=str(nb_path), mode="exec"), ns)
            last_val = None
            if last_expr is not None:
                last_val = eval(compile(ast.Expression(last_expr.value), filename=str(nb_path), mode="eval"), ns)

        stdout_text = buf.getvalue()
        if stdout_text:
            outputs.insert(
                0,
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": [line + "\n" for line in stdout_text.rstrip("\n").split("\n")],
                },
            )
        if last_val is not None:
            outputs.append(_object_to_display_output(last_val, output_type="execute_result", exec_count=exec_counter))

        cell["execution_count"] = exec_counter
        cell["outputs"] = outputs

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    print(f"Executed notebook with {exec_counter} cells and saved outputs to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nb-path", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--figures-dir", type=str, default=None)
    parser.add_argument("--out-path", type=str, default=None)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    nb_path = Path(args.nb_path) if args.nb_path else (repo_root / "notebooks" / "optimization_experiments.ipynb")
    results_dir = Path(args.results_dir) if args.results_dir else (repo_root / "results")
    figures_dir = Path(args.figures_dir) if args.figures_dir else (repo_root / "figures")
    out_path = Path(args.out_path) if args.out_path else nb_path
    execute_notebook(nb_path, repo_root, results_dir, figures_dir, out_path)


if __name__ == "__main__":
    main()
