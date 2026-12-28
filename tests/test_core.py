from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from graphite_field.core import Box, Drawing, FieldError, canonical, parse_prompt
from graphite_field.geometry import reference_drawing
from graphite_field.operator import DEMO_PROMPT, apply_edit, export
from graphite_field.project import Store
from graphite_field.render import Renderer, clip_mask, erase, redraw


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.scene = parse_prompt(DEMO_PROMPT)
        self.drawing = reference_drawing(self.scene)

    def test_out_of_range_integer_coordinates_are_contract_errors(self):
        # Python integers can exceed binary64 range without the coordinate
        # being a valid finite normalized drawing value.
        for value in (10**400, -(10**400)):
            with self.assertRaises(FieldError) as raised:
                Box(value, 0, 1, 1).validate()
            self.assertEqual(raised.exception.code, "box")
            drawing = self.drawing.to_dict()
            drawing["scene"]["subjects"][0]["x"] = value
            with self.assertRaises(FieldError) as raised:
                Drawing.decode(drawing)
            self.assertEqual(raised.exception.code, "subject")
        self.assertEqual(Box(0, 0, 1, 1).validate(), Box(0, 0, 1, 1))

    def test_prompt_count_location_controls(self):
        self.assertEqual([s.kind for s in self.scene.subjects], ["lamp", "sphere", "vase"])
        self.assertEqual([s.x for s in self.scene.subjects], [.50, .24, .76])
        self.assertEqual(self.scene.paper, "rough")
        self.assertEqual(self.scene.shadow, 35)
        self.assertEqual(self.scene.atmosphere, "moon")

    def test_coordinates_and_plural_count(self):
        scene = parse_prompt("Two pines, one cube at 0.71,0.36. Front.")
        self.assertEqual(len(scene.subjects), 3)
        self.assertEqual((scene.subjects[-1].x, scene.subjects[-1].y), (.71, .36))
        self.assertEqual(scene.view, "front")

    def test_sign_is_editable_and_quoted_words_do_not_create_subjects(self):
        scene = parse_prompt('one vase right. Sign reads "CUBE 7!". Shadows left.')
        self.assertEqual([subject.kind for subject in scene.subjects], ["vase"])
        self.assertEqual(scene.shadow, 180)
        drawing = reference_drawing(scene)
        marks = [stroke for stroke in drawing.strokes if stroke.id.startswith("sign-")]
        self.assertGreater(len(marks), 5)
        self.assertEqual(Drawing.decode(drawing.to_dict()).strokes, drawing.strokes)
        self.assertTrue(all(mark.layer == "contour" and mark.subject == -1 for mark in marks))
        edited = apply_edit(drawing, "stroke", {"mark": marks[0].id, "delete": True})
        self.assertEqual(len(edited.strokes), len(drawing.strokes) - 1)
        renderer = Renderer()
        self.assertNotEqual(renderer.render(drawing, 130, 100).tobytes(),
                            renderer.render(edited, 130, 100).tobytes())

    def test_sign_parsing_rejects_bad_requests(self):
        for prompt in ('sphere. Sign reads "OPEN', 'sphere. Sign reads "😀".',
                       "sphere. Sign reads A. Sign reads B.", "sphere. Sign reads " + "A" * 25):
            with self.subTest(prompt=prompt), self.assertRaises(FieldError) as error:
                parse_prompt(prompt)
            self.assertEqual(error.exception.code, "sign_text")

    def test_invalid_prompt_and_nan(self):
        for call in (lambda: parse_prompt("a cat"), lambda: parse_prompt("cube", softness=float("nan")),
                     lambda: parse_prompt("sphere", seed=-1), lambda: parse_prompt("sphere at 0.01,0.5")):
            with self.assertRaises(FieldError):
                call()

    def test_drawings_round_trip(self):
        self.assertEqual(Drawing.decode(json.loads(self.drawing.encode())), self.drawing)

    def test_rejects_unknown_versions(self):
        for version in (True, 0, 2):
            with self.assertRaisesRegex(FieldError, "Unsupported drawing version"):
                Drawing.decode(self.drawing.to_dict() | {"version": version})

    def test_invalid_pressure_rejected(self):
        invalid = replace(self.drawing.strokes[0], pressure=1.01)
        with self.assertRaises(FieldError):
            replace(self.drawing, strokes=(invalid, *self.drawing.strokes[1:])).validate()

    def test_invalid_layer_order_is_rejected(self):
        with self.assertRaisesRegex(FieldError, "layer order"):
            replace(self.drawing, strokes=self.drawing.strokes[::-1]).validate()

    def test_rotation_and_replay_are_deterministic(self):
        renderer = Renderer()
        before = renderer.render(self.drawing, 259, 133).tobytes()
        self.assertEqual(before, Renderer(0).render(self.drawing, 259, 133).tobytes())
        self.assertNotEqual(before, renderer.render(self.drawing, 259, 133, layers=["construction"]).tobytes())
        self.assertNotEqual(before, renderer.render(self.drawing, 259, 133, mode="alpha").tobytes())

    def test_redraw_clips_and_repins(self):
        region = Box(.57, .51, .98, .94)
        protect = (Box(.66, .52, .82, .72),)
        edit = redraw(self.drawing, region, protect, 216, .97)
        renderer = Renderer(12)
        base = np.asarray(renderer.render(self.drawing, 277, 147))
        changed = np.asarray(renderer.render(edit, 277, 147))
        delta = np.any(base != changed, axis=-1)
        allowed = clip_mask(region, protect, 277, 147)
        self.assertGreater(int(delta.sum()), 0)
        self.assertEqual(int((delta & ~allowed).sum()), 0)
        self.assertEqual(edit.strokes, self.drawing.strokes)
        self.assertEqual(Drawing.decode(edit.to_dict()), edit)

    def test_full_keep_out(self):
        region = Box(.57, .51, .98, .94)
        edited = redraw(self.drawing, region, (Box(0, 0, 1, 1),), 215, .4)
        r = Renderer()
        self.assertEqual(r.render(self.drawing, 100, 85).tobytes(), r.render(edited, 100, 85).tobytes())

    def test_destructive_eraser_is_an_editable_mark(self):
        edited = erase(self.drawing, ((.06, .50), (.90, .50)))
        renderer = Renderer()
        self.assertEqual(edited.strokes[-1].layer, "eraser")
        self.assertNotEqual(renderer.render(self.drawing, 108, 144).tobytes(),
                            renderer.render(edited, 108, 144).tobytes())

    def test_single_stroke_pressure(self):
        stroke = self.drawing.strokes[0]
        edited = apply_edit(self.drawing, "stroke", {"mark": stroke.id, "pressure": .05})
        self.assertEqual(edited.strokes[0].pressure, .05)
        self.assertEqual(edited.strokes[1:], self.drawing.strokes[1:])

    def test_project_branching_and_restart(self):
        with TemporaryDirectory() as folder:
            first = Store(Path(folder))
            root = first.put(self.drawing)
            a = first.put(erase(self.drawing, ((.2, .3),)), root.identity, "erase")
            b = first.put(erase(self.drawing, ((.3, .4),)), root.identity, "erase")
            reopened = Store(Path(folder))
            self.assertNotEqual(a.identity, b.identity)
            self.assertEqual(reopened.get(root.identity).drawing, self.drawing)
            self.assertEqual(reopened.lineage(a.identity)[-1]["id"], root.identity)
            self.assertEqual(reopened.put(b.drawing, root.identity, "erase").identity, b.identity)

    def test_rejects_invalid_snapshot_metadata_even_with_matching_digest(self):
        from graphite_field.core import digest
        with TemporaryDirectory() as folder:
            path = Path(folder)
            store = Store(path)
            valid = store.put(self.drawing)
            payload = json.loads(valid.encode())
            for update, code in (({"version": True}, "snapshot"),
                                 ({"parent": "not-an-id"}, "snapshot"),
                                 ({"action": "unknown"}, "snapshot")):
                data = payload | update
                raw = canonical(data)
                identity = (valid.identity if "version" in update else digest(raw))
                (path / (identity + ".json")).write_bytes(raw)
                with self.subTest(update=update):
                    with self.assertRaises(FieldError) as error:
                        store.get(identity)
                    self.assertEqual(error.exception.code, code)
            (path / (valid.identity + ".json")).write_bytes(valid.encode())
            self.assertEqual(store.get(valid.identity), valid)

    def test_recomputed_snapshot_payload_has_different_identity(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            record = Store(path).put(self.drawing)
            payload = json.loads(record.encode())
            payload["action"] = "import"
            (path / f"{record.identity}.json").write_bytes(canonical(payload))
            with self.assertRaisesRegex(FieldError, "digest"):
                Store(path).get(record.identity)

    def test_export_signatures_and_image_budget(self):
        r = Renderer()
        self.assertTrue(export(self.drawing, r, "png", 96, 88).startswith(b"\x89PNG"))
        self.assertTrue(export(self.drawing, r, "pdf", 96, 88).startswith(b"%PDF"))
        svg = export(self.drawing, r, "svg", 96, 88)
        self.assertIn(b'id="construction"', svg)
        self.assertNotIn(b'smudge', svg)
        with self.assertRaises(FieldError):
            r.render(self.drawing, 4096, 4096)

    def test_cli_reports_typed_input_error(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "drawing.json"
            result = subprocess.run([sys.executable, "-m", "graphite_field", "generate", "one alien",
                                     "-o", str(output)], capture_output=True, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(json.loads(result.stdout)["error"]["code"], "prompt")
            self.assertFalse(output.exists())

    def test_cli_serve_rejects_port_outside_range(self):
        for port in ("-1", "65536", "70000"):
            with self.subTest(port=port):
                result = subprocess.run([sys.executable, "-m", "graphite_field", "serve", "--port", port],
                                        capture_output=True, text=True, timeout=10, check=False)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(json.loads(result.stdout)["error"]["code"], "port")

    def test_cli_train_without_torch_reports_learn_extra(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "training"
            script = (
                "import sys; sys.modules['torch'] = None; "
                "from graphite_field.cli import main; "
                "raise SystemExit(main(['train', '-o', sys.argv[1]]))"
            )
            result = subprocess.run([sys.executable, "-c", script, str(output)],
                                    capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(json.loads(result.stdout)["error"]["code"], "ml_dependency")
            self.assertFalse(output.exists())

    def test_svg_exports_single_point_marks_as_visible_dots(self):
        import xml.etree.ElementTree as ET
        drawing = reference_drawing(parse_prompt('one vase. Sign reads "A."'))
        svg = ET.fromstring(export(drawing, Renderer(), "svg", 96, 88))
        elements = {node.attrib["id"]: node for node in svg.iter() if "id" in node.attrib}
        contour = [mark for mark in drawing.strokes if mark.layer == "contour"]
        dots = [mark for mark in contour if len(set(mark.points)) == 1]
        self.assertGreater(len(dots), 0)
        for mark in dots:
            node = elements[mark.id]
            self.assertTrue(node.tag.endswith("}circle"))
            self.assertAlmostEqual(float(node.attrib["cx"]), mark.points[0][0]*1000, places=3)
            self.assertAlmostEqual(float(node.attrib["cy"]), mark.points[0][1]*1000, places=3)
            self.assertAlmostEqual(float(node.attrib["r"]), mark.width*500, places=3)
            self.assertAlmostEqual(float(node.attrib["fill-opacity"]), mark.pressure, places=4)
        for mark in contour:
            if mark not in dots:
                self.assertTrue(elements[mark.id].tag.endswith("}polyline"))
