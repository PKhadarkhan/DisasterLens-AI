"""Import only static scenario literals and named PNG pairs. Never execute archive code."""
import ast
import json
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples"
IDS = {"cyclone_landfall":"port_cyclone", "flash_flood":"flash_flood",
       "cloud_obscured_aftermath":"cloud_cover"}


class Reports(ast.NodeTransformer):
    def visit_Call(self, node):
        if not isinstance(node.func, ast.Name) or node.func.id != "_rep":
            raise ValueError("Unexpected expression")
        return ast.Tuple(elts=node.args, ctx=ast.Load())


def convert(source):
    OUT.mkdir(exist_ok=True)
    (OUT / "tiles").mkdir(exist_ok=True)
    with ZipFile(source) as z:
        prefix = "DisasterLens-AI/"
        tree = ast.parse(z.read(prefix + "app/data/scenarios_builder.py"))
        literals = {node.target.id: node.value for node in tree.body if isinstance(node, ast.AnnAssign)}
        scenarios = ast.literal_eval(Reports().visit(literals["SCENARIO_DATA"]))
        zones = ast.literal_eval(literals["BASE_ZONES"])
        labels = {}
        for original, sid in IDS.items():
            cases = []
            labels[sid] = {}
            for i, zone in enumerate(zones, 1):
                zid = f"Z{i:02}"
                if zone["zone_id"] != zid:
                    raise ValueError("Unexpected zone order")
                values = scenarios[original][zid]
                name = zid + " · " + zone["name"]
                labels[sid][name] = values["gt_severity"]
                row = dict(location=name, latitude=round(17.716-(zone["row"]+.5)*.019,6),
                           longitude=round(83.162+(zone["col"]+.5)*.020,6),
                           image_source="Imported synthetic overhead tiles · " + original,
                           report_source="Scripted sources · " + ", ".join(r[1] for r in values["reports"]),
                           report="\n".join(r[0] for r in values["reports"]) or None)
                for field, suffix in (("image_path","post"),("before_image_path","pre")):
                    path = f"tiles/{original}_{zid}_{suffix}.png"
                    payload = z.read(prefix+"data/"+path)
                    if not payload.startswith(bytes.fromhex("89504e47")):
                        raise ValueError("Invalid PNG")
                    (OUT / path).write_bytes(payload)
                    row[field] = "samples/" + path
                cases.append(row)
            (OUT / f"{sid}.json").write_text(json.dumps(cases,indent=2), encoding="utf8")
        (OUT / "references.json").write_text(json.dumps(labels,indent=2),encoding="utf8")


if __name__ == "__main__":
    convert(sys.argv[1])
