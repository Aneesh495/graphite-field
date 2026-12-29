import base64
import tempfile
import unittest
from pathlib import Path

from graphite_field.browser import BrowserStudio, dispatch
from graphite_field.core import FieldError
from graphite_field.operator import generate
from graphite_field.project import Store
from graphite_field.render import Renderer, encode_image


class BrowserStudioTests(unittest.TestCase):
    def test_native_snapshot_roundtrip_and_isolation(self):
        browser = BrowserStudio()
        args = {"prompt": "One sphere at left. Sign reads \"FIELD 2\".", "controls": {"seed": 42}}
        first = browser.handle("generate", args)
        drawing = generate(args["prompt"], args["controls"])
        with tempfile.TemporaryDirectory() as tmp:
            native = Store(Path(tmp)).put(drawing)
            self.assertEqual(first["id"], native.identity)
        params = {"w": 320, "h": 256}
        png = browser.handle("image", {"id": first["id"], "params": params})
        self.assertEqual(base64.b64decode(png["bytes"]), encode_image(Renderer().render(drawing, 320, 256)))
        edited = browser.handle("edit", {"id": first["id"], "action": "stroke",
                                "mark": first["strokes"][0]["id"], "pressure": .3})
        self.assertEqual(edited["parent"], first["id"])
        self.assertEqual(browser.handle("snapshot", {"id": first["id"]}), first)
        exported = browser.handle("export", {"id": edited["id"], "params": {"format": "json"}})
        imported = browser.handle("import", __import__("json").loads(base64.b64decode(exported["bytes"])))
        self.assertEqual(imported["drawing_id"], edited["drawing_id"])
        # Raw JSON survives the JS bridge without turning real-valued 1.0 into 1.
        import json
        raw = base64.b64decode(exported["bytes"]).decode()
        self.assertEqual(json.loads(dispatch("import", json.dumps(raw)))["value"]["drawing_id"], edited["drawing_id"])
        with self.assertRaises(FieldError):
            BrowserStudio().handle("snapshot", {"id": first["id"]})
        with self.assertRaises(FieldError):
            browser.handle("image", {"id": first["id"], "params": {"w": 10000, "h": 10000}})


if __name__ == "__main__":
    unittest.main()
