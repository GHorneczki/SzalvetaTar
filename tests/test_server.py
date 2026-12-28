from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2
from fastapi.testclient import TestClient
import httpx
from openpyxl import Workbook

from szalvetatar.agent import AgentManager, create_app as create_agent_app
from szalvetatar.server import create_server_app
from szalvetatar.storage import CatalogRepository, Database, import_boxes_from_excel
from tests.test_agent import FakeCameraService

DATA_DIR = REPO_ROOT / "tests" / "data"


class ServerApiTests(unittest.TestCase):
    def test_end_to_end_scan_commit_search_box_events_and_export(self) -> None:
        charuco_img = cv2.imread(str(DATA_DIR / "charuco.jpg"), cv2.IMREAD_COLOR)
        empty_img = cv2.imread(str(DATA_DIR / "empty_felt_mat.jpg"), cv2.IMREAD_COLOR)
        napkin1_img = cv2.imread(str(DATA_DIR / "napkin1.jpg"), cv2.IMREAD_COLOR)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            agent_mgr = AgentManager(
                camera=FakeCameraService([charuco_img, empty_img, napkin1_img]),
                state_dir=tmp / "agent",
            )
            agent_app = create_agent_app(manager=agent_mgr)
            agent_client = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=agent_app),
                base_url="http://agent",
            )
            server_app = create_server_app(
                data_dir=tmp / "nas",
                static_dir=tmp / "no_static",
                agent_client=agent_client,
            )

            with TestClient(server_app) as client:
                # Seed boxes (verify POST uniqueness returns 409 and PUT updates cleanly)
                c126 = client.post(
                    "/api/boxes",
                    json={
                        "code": "126",
                        "shelf_side": "Jobb oldali polc",
                        "shelf_row": 3,
                        "size_category": "18",
                        "material": "T",
                        "symmetry": "4E",
                        "border_codes": "VVT",
                        "themes": "Karácsony",
                    },
                )
                self.assertEqual(c126.status_code, 201)
                dup_box = client.post("/api/boxes", json={"code": "126", "size_category": "18"})
                self.assertEqual(dup_box.status_code, 409)
                upd_box = client.put(
                    "/api/boxes/126",
                    json={
                        "code": "126",
                        "shelf_side": "Jobb oldali polc",
                        "shelf_row": 3,
                        "size_category": "18",
                        "material": "T",
                        "symmetry": "4E, 3+1",
                        "border_codes": "VVT, VNT",
                        "themes": "Karácsony, Csillag",
                    },
                )
                self.assertEqual(upd_box.status_code, 200)
                client.post(
                    "/api/boxes",
                    json={
                        "code": "129",
                        "shelf_side": "Jobb oldali polc",
                        "shelf_row": 3,
                        "size_category": "18",
                        "material": "T",
                        "symmetry": "4E",
                        "border_codes": "VVT",
                        "themes": "Virág",
                    },
                )

                # Rich box filtering
                filt_boxes = client.get(
                    "/api/boxes",
                    params={"material": "T", "symmetry": "3+1", "border_code": "VNT", "themes": "karacsony"},
                )
                self.assertEqual(filt_boxes.status_code, 200)
                self.assertEqual([b["code"] for b in filt_boxes.json()["items"]], ["126"])

                # Scanner status & open
                st = client.get("/api/scanner/status")
                self.assertEqual(st.status_code, 200)
                self.assertTrue(st.json()["online"])

                self.assertEqual(
                    client.post("/api/scanner/camera/open", json={"camera_index": 1}).status_code,
                    200,
                )
                self.assertEqual(client.post("/api/scanner/calibrate").status_code, 200)
                self.assertEqual(client.post("/api/scanner/reference").status_code, 200)

                # Phase 6 live-crop status proxy & stream view validation
                live_resp = client.get("/api/scanner/live")
                self.assertEqual(live_resp.status_code, 200)
                self.assertTrue(live_resp.json()["active"])
                self.assertEqual(
                    client.get("/api/scanner/stream?view=invalid").status_code, 400
                )
                with client.stream("GET", "/api/scanner/stream?view=crop") as crop_stream:
                    self.assertEqual(crop_stream.status_code, 200)
                    crop_stream.close()

                cap_resp = client.post("/api/scanner/capture", json={"padding_mm": 2.0})
                self.assertEqual(cap_resp.status_code, 200)
                cap = cap_resp.json()
                self.assertEqual(cap["suggested_size_category"], "18")
                self.assertIsNotNone(cap["classification"])
                self.assertIsNone(cap["classification"].get("embedding"))
                self.assertEqual(cap["classification"]["symmetry"], "4E")
                self.assertEqual(cap["classification"]["border_code"], "NVT")

                # Box suggestion ranks 126 first for Christmas 18T 4E VVT
                sug = client.get(
                    "/api/boxes/suggest",
                    params={
                        "size_category": "18",
                        "material": "T",
                        "symmetry": "4E",
                        "border_code": "VVT",
                        "tags": ["Karácsony"],
                    },
                )
                self.assertEqual(sug.status_code, 200)
                self.assertEqual(sug.json()["items"][0]["code"], "126")

                # Commit scan into NAS DB + MediaStore
                commit_resp = client.post(
                    "/api/scanner/commit",
                    json={
                        "capture_id": cap["capture_id"],
                        "name": "Arany csillagos karácsonyi",
                        "notes": "Fehér alapon arany csillagok",
                        "width_mm": cap["folded_width_cm"] * 10.0,
                        "height_mm": cap["folded_height_cm"] * 10.0,
                        "size_category": "18",
                        "shape": cap["shape"],
                        "material": "T",
                        "symmetry": "4E",
                        "border_code": "VVT",
                        "rotation_deg": cap["rotation_deg"],
                        "quantity": 3,
                        "box_code": "126",
                        "tags": ["Karácsony", "Csillag", "Fehér", "Ünnepi"],
                        "auto_tags": ["Csillag", "Fehér"],
                        "quad_norm": cap["quad_norm"],
                    },
                )
                self.assertEqual(commit_resp.status_code, 201)
                saved = commit_resp.json()
                nid = saved["id"]
                self.assertEqual(saved["box_code"], "126")
                self.assertEqual(saved["quantity"], 3)
                self.assertEqual(saved["status"], "in_box")
                self.assertIsNone(saved["mat_path"])
                self.assertIsNone(saved["raw_path"])
                self.assertEqual(len(saved["box_events"]), 1)
                tag_sources = {t["display_name"]: t["source"] for t in saved["tags"]}
                self.assertEqual(tag_sources["Csillag"], "auto")
                self.assertEqual(tag_sources["Karácsony"], "manual")
                self.assertEqual(client.get("/api/boxes").json()["last_used_box_code"], "126")

                # Phase 7 + Upgrade: k-NN similarity & duplicate detection on second matching scan
                cap_knn = client.post("/api/scanner/capture", json={"padding_mm": 2.0})
                self.assertEqual(cap_knn.status_code, 200)
                cap_knn_json = cap_knn.json()
                cls_knn = cap_knn_json["classification"]
                self.assertIn(nid, cls_knn["similar_napkin_ids"])
                self.assertIn("knn", cls_knn["engine"])
                knn_tag_names = {t["name"] for t in cls_knn["suggested_tags"]}
                self.assertIn("Ünnepi", knn_tag_names)
                self.assertEqual(len(cap_knn_json["duplicates"]), 1)
                self.assertEqual(cap_knn_json["duplicates"][0]["napkin_id"], nid)
                self.assertGreaterEqual(cap_knn_json["duplicates"][0]["similarity"], 0.90)

                # Direct duplicate check endpoint
                crop_bytes = client.get(f"/api/media/{saved['cropped_path']}").content
                dup_ep = client.post(
                    "/api/napkins/check-duplicate",
                    files={"file": ("crop.jpg", crop_bytes, "image/jpeg")},
                )
                self.assertEqual(dup_ep.status_code, 200)
                self.assertEqual(dup_ep.json()["duplicates"][0]["napkin_id"], nid)

                # Side-by-side SIFT comparison endpoint
                cmp_resp = client.get(f"/api/scanner/captures/{cap_knn_json['capture_id']}/compare/{nid}")
                self.assertEqual(cmp_resp.status_code, 200)
                cmp_data = cmp_resp.json()
                self.assertGreaterEqual(cmp_data["similarity"], 0.90)
                self.assertGreater(len(cmp_data["matches"]), 0)

                # Box summary endpoint (exact theme counts + detected contents + 404 for unknown box)
                sum_resp = client.get("/api/boxes/126/summary")
                self.assertEqual(sum_resp.status_code, 200)
                sum_data = sum_resp.json()
                self.assertEqual(sum_data["box"]["code"], "126")
                self.assertEqual(sum_data["napkin_count"], 1)
                tc_map = {t["name"]: t["count"] for t in sum_data["theme_counts"]}
                self.assertEqual(tc_map.get("Karácsony"), 1)
                self.assertEqual(tc_map.get("Csillag"), 1)
                det_contents = sum_data["detected_contents"]
                self.assertEqual(det_contents["size_categories"], ["18"])
                self.assertEqual(det_contents["materials"], ["T"])
                self.assertEqual(det_contents["symmetries"], ["4E"])
                self.assertEqual(det_contents["border_codes"], ["VVT"])
                self.assertIn("Karácsony", det_contents["tags"])
                self.assertEqual(client.get("/api/boxes/999/summary").status_code, 404)

                # Box compatibility enforcement: size, material & optional locks
                bad_size = client.patch(f"/api/napkins/{nid}", json={"size_category": "21"})
                self.assertEqual(bad_size.status_code, 400)
                bad_mat = client.patch(f"/api/napkins/{nid}", json={"material": "R"})
                self.assertEqual(bad_mat.status_code, 400)
                lock_resp = client.put(
                    "/api/boxes/126",
                    json={
                        "code": "126",
                        "lock_symmetry": True,
                        "lock_border": True,
                        "lock_themes": True,
                    },
                )
                self.assertEqual(lock_resp.status_code, 200)
                self.assertTrue(lock_resp.json()["lock_symmetry"])
                self.assertEqual(
                    client.patch(f"/api/napkins/{nid}", json={"symmetry": "4K"}).status_code,
                    400,
                )
                self.assertEqual(
                    client.patch(f"/api/napkins/{nid}", json={"border_code": "NN∅"}).status_code,
                    400,
                )
                self.assertEqual(
                    client.patch(f"/api/napkins/{nid}", json={"tags": ["Halloween"]}).status_code,
                    400,
                )
                # Compatible change stays allowed
                self.assertEqual(
                    client.patch(f"/api/napkins/{nid}", json={"symmetry": "3+1"}).status_code,
                    200,
                )
                # Unlock & restore symmetry for downstream assertions
                client.put(
                    "/api/boxes/126",
                    json={"code": "126", "lock_symmetry": False, "lock_border": False, "lock_themes": False},
                )
                client.patch(f"/api/napkins/{nid}", json={"symmetry": "4E"})

                # Phase 7: single & bulk classify endpoints
                single_cls = client.post(f"/api/napkins/{nid}/classify?apply=false")
                self.assertEqual(single_cls.status_code, 200)
                self.assertEqual(single_cls.json()["classification"]["symmetry"], "4E")

                bulk_cls = client.post(
                    "/api/napkins/classify-bulk",
                    json={"ids": [nid], "only_untagged": False},
                )
                self.assertEqual(bulk_cls.status_code, 200)
                self.assertEqual(bulk_cls.json()["processed"], 1)

                # Serve thumbnail & cropped media with immutable caching
                thumb_resp = client.get(f"/api/media/{saved['thumbnail_path']}")
                self.assertEqual(thumb_resp.status_code, 200)
                self.assertEqual(thumb_resp.headers["content-type"], "image/jpeg")
                self.assertIn("immutable", thumb_resp.headers.get("cache-control", ""))

                # Diacritic-insensitive FTS5 search ("karacsony" matches "Karácsony")
                search = client.get("/api/napkins", params={"q": "karacsony"})
                self.assertEqual(search.status_code, 200)
                self.assertEqual(search.json()["total"], 1)
                self.assertEqual(search.json()["items"][0]["id"], nid)

                # Multi-tag AND / OR filtering
                and_ok = client.get(
                    "/api/napkins",
                    params=[("tags", "Karácsony"), ("tags", "Csillag"), ("tag_mode", "and")],
                )
                self.assertEqual(and_ok.json()["total"], 1)
                and_miss = client.get(
                    "/api/napkins",
                    params=[("tags", "Karácsony"), ("tags", "Halloween"), ("tag_mode", "and")],
                )
                self.assertEqual(and_miss.json()["total"], 0)
                or_ok = client.get(
                    "/api/napkins",
                    params=[("tags", "Karácsony"), ("tags", "Halloween"), ("tag_mode", "or")],
                )
                self.assertEqual(or_ok.json()["total"], 1)

                # Matrix & border code filtering
                mat_ok = client.get("/api/napkins", params={"symmetry": "4E", "border_code": "VVT"})
                self.assertEqual(mat_ok.json()["total"], 1)
                mat_miss = client.get("/api/napkins", params={"symmetry": "3+1"})
                self.assertEqual(mat_miss.json()["total"], 0)
                border_miss = client.get("/api/napkins", params={"border_code": "NN∅"})
                self.assertEqual(border_miss.json()["total"], 0)

                # Quantity filtering & update
                self.assertEqual(client.get("/api/napkins", params={"min_quantity": 3}).json()["total"], 1)
                self.assertEqual(client.get("/api/napkins", params={"min_quantity": 5}).json()["total"], 0)
                qty_upd = client.patch(f"/api/napkins/{nid}", json={"quantity": 4})
                self.assertEqual(qty_upd.status_code, 200)
                self.assertEqual(qty_upd.json()["quantity"], 4)

                # Remove napkin from box -> updates status and logs box_event
                upd = client.patch(
                    f"/api/napkins/{nid}",
                    json={"box_code": None, "box_event_note": "Kivéve ajándékozáshoz"},
                )
                self.assertEqual(upd.status_code, 200)
                self.assertEqual(upd.json()["status"], "removed")
                self.assertIsNone(upd.json()["box_code"])
                self.assertEqual(upd.json()["box_events"][0]["event_type"], "removed")
                self.assertEqual(upd.json()["box_events"][0]["from_box"], "126")

                # Move back into box 129
                upd2 = client.patch(f"/api/napkins/{nid}", json={"box_code": "129"})
                self.assertEqual(upd2.status_code, 200)
                self.assertEqual(upd2.json()["status"], "in_box")
                self.assertEqual(upd2.json()["box_events"][0]["event_type"], "placed")

                # Batched pagination check (limit/offset)
                page0 = client.get("/api/napkins", params={"limit": 1, "offset": 0})
                self.assertEqual(page0.status_code, 200)
                self.assertEqual(page0.json()["total"], 1)
                self.assertEqual(len(page0.json()["items"]), 1)
                page1 = client.get("/api/napkins", params={"limit": 1, "offset": 1})
                self.assertEqual(page1.status_code, 200)
                self.assertEqual(page1.json()["total"], 1)
                self.assertEqual(len(page1.json()["items"]), 0)

                # Export ZIP
                exp = client.post("/api/export/zip", json={"ids": [nid]})
                self.assertEqual(exp.status_code, 200)
                with zipfile.ZipFile(BytesIO(exp.content)) as zf:
                    names = zf.namelist()
                    self.assertIn("katalogus.csv", names)
                    self.assertIn("katalogus.json", names)
                    self.assertTrue(any(n.startswith("images/") for n in names))

                # Full backup ZIP
                bak = client.get("/api/export/backup")
                self.assertEqual(bak.status_code, 200)
                with zipfile.ZipFile(BytesIO(bak.content)) as zf:
                    self.assertIn("szalvetatar.db", zf.namelist())

                # Delete napkin removes DB row and files
                del_resp = client.delete(f"/api/napkins/{nid}")
                self.assertEqual(del_resp.status_code, 200)
                self.assertEqual(client.get(f"/api/napkins/{nid}").status_code, 404)

    def test_excel_importer_flat_fallback(self) -> None:
        wb = Workbook()
        ws = wb.active
        ws.title = "Dobozok"
        ws.append(["code", "size_category", "material", "symmetry", "border_codes", "themes", "shelf_side", "shelf_row"])
        ws.append(["012", "18", "N", "2+2Á", "VNT", "Karácsony, Virág", "Jobb oldali polc", 6])
        buf = BytesIO()
        wb.save(buf)

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(Path(tmpdir) / "test.db")
            db.initialize(seed_tags=True)
            repo = CatalogRepository(db)
            stats = import_boxes_from_excel(buf.getvalue(), repo)
            self.assertEqual(stats["boxes_imported"], 1)
            box = repo.get_box("012")
            self.assertIsNotNone(box)
            self.assertEqual(box["size_category"], "18")
            self.assertEqual(box["material"], "N")
            self.assertEqual(box["shelf_row"], 6)

    def test_spa_static_serving(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            static_dir = tmp / "dist"
            static_dir.mkdir(parents=True)
            (static_dir / "index.html").write_text(
                "<!doctype html><html lang='hu'><title>SzalvétaTár</title></html>",
                encoding="utf-8",
            )
            app = create_server_app(data_dir=tmp / "data", static_dir=static_dir)
            with TestClient(app) as client:
                r = client.get("/")
                self.assertEqual(r.status_code, 200)
                self.assertIn("SzalvétaTár", r.text)
                self.assertEqual(client.get("/api/health").status_code, 200)
                self.assertEqual(client.get("/api/does-not-exist").status_code, 404)


if __name__ == "__main__":
    unittest.main()
