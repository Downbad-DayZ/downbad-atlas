"""Local web app. Listens on this computer only."""
import json
import struct
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from . import pipeline, planner, build, assets, unpack, roles, harvest, painter, edits, studio, terrain
from urllib.parse import parse_qs, urlparse
from .locations import TYPES
from . import appdirs as _dirs

HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = _dirs.DATA_DIR
SETTINGS_PATH = os.path.join(APP_DIR, "settings.json")
JOB = pipeline.Job()
LOCK = threading.Lock()
UPDATE = {}          # filled by check_update(): version and download page of a newer release, if there is one


def _vnum(v):
    out = []
    for part in str(v).lstrip("vV").split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def check_update():
    """Ask GitHub once whether a newer Atlas has been released. Silent when offline. Sends nothing about the user.
    Both editions publish from one repository: DownBad's Atlas uses tags like v1.19.5, the public map generator
    gen-v1.19.5, and each only looks at its own."""
    import urllib.request
    try:
        req = urllib.request.Request(f"https://api.github.com/repos/{_dirs.UPDATE_REPO}/releases?per_page=30",
                                     headers={"User-Agent": "DownBadAtlas/" + pipeline.VERSION, "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=8) as r:
            rels = json.loads(r.read().decode())
        mine = (lambda t: t.lower().startswith("gen-v")) if _dirs.PUBLIC else (lambda t: t[:1] in "vV")
        best = None
        for rel in rels:
            tag = str(rel.get("tag_name") or "")
            if rel.get("draft") or rel.get("prerelease") or not mine(tag):
                continue
            if best is None or _vnum(tag.split("v", 1)[-1]) > _vnum(best[0].split("v", 1)[-1]):
                best = (tag, rel)
        if best and _vnum(best[0].split("v", 1)[-1]) > _vnum(pipeline.VERSION):
            UPDATE.update(version=best[0].split("v", 1)[-1], url=str(best[1].get("html_url") or f"https://github.com/{_dirs.UPDATE_REPO}/releases"))
    except Exception:
        pass


def load_settings():
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _run_job(fn, *args):
    """Run a build, scan or rename in the background. Whatever happens inside, the "running" flag is released, so
    one failure can never leave Atlas refusing every later build with "A build is already running"."""
    JOB.running = True

    def go():
        try:
            fn(*args)
        except Exception as e:              # the job's own handling missed it: show it rather than hang
            JOB.error = JOB.error or (str(e) or type(e).__name__)
            try:
                JOB.log(f"ERROR: {JOB.error}")
            except Exception:
                pass
        finally:
            JOB.running = False
    threading.Thread(target=go, daemon=True).start()


def migrate_settings():
    """Settings written before version 1.0 had no switch for copying mod models into a map: those maps were built
    with it on, so it stays on for them. A fresh install starts with it off."""
    s = load_settings()
    if s and "bundle_mods" not in s and any(k in s for k in ("output_dir", "asset_folders", "mods_off")):
        s["bundle_mods"] = True
        try:
            save_settings(s)
        except OSError:
            pass
    if s and not s.get("exact_edits_1_5"):
        # 1.3 to 1.5 lowered the land wherever it covered pavement from an editor file. Builders sink pieces into
        # the ground on purpose, so from 1.5.1 the land is left alone unless the user asks for this.
        s["edits_fit_land"] = False
        s["exact_edits_1_5"] = True
        try:
            save_settings(s)
        except OSError:
            pass
    if s and not s.get("exact_edits_1_3"):
        # 1.1.3 and 1.2 switched slope-laying on for everyone; it moved pieces builders had placed on purpose.
        # From 1.3 editor files are baked exactly as saved unless the user turns this back on.
        s["edits_follow_slope"] = False
        s["exact_edits_1_3"] = True
        try:
            save_settings(s)
        except OSError:
            pass


def save_settings(s):
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1)


def library_summary():
    lib = assets.load(APP_DIR)
    if not lib:
        return dict(scanned=False)
    total = len(lib.get("models", []))
    return dict(scanned=True, when=lib.get("scanned"), total=total, sized=total - lib.get("unsized", 0),
                counts=lib.get("counts", {}), calibrated=bool(lib.get("rule")))


def run_scan(settings, job):
    job.running, job.error, job.result, job.progress = True, None, None, 0.01
    try:
        _, paths = build.check_setup(settings)
        folders = [f.strip() for f in (settings.get("asset_folders") or "").replace(";", "\n").split("\n") if f.strip()]
        missing = [f for f in folders if not os.path.isdir(f)]
        for f in missing:
            job.log(f"WARNING: asset folder not found: {f}")
        assets.scan(paths["work_drive"], folders, job.log, lambda f: setattr(job, "progress", f),
                    os.path.join(APP_DIR, "library"))
        job.result = dict(scan=True)
    except Exception as e:
        job.error = str(e)
        job.log("STOPPED: " + str(e))
    finally:
        job.running = False


def installed_mods(settings):
    _, paths = build.check_setup(settings)
    return unpack.installed_mods(paths.get("game") or "")


def mods_summary(settings):
    """Mods in the library, what Atlas will place from each, and whether each is switched on."""
    lib = assets.load(APP_DIR)
    if not lib:
        return []
    rl = roles.load(os.path.join(APP_DIR, "library"), lib)
    off = {o.lower() for o in settings.get("mods_off", ["DownbadServer"])}
    out = roles.summary(lib, rl)
    for m in out:
        m["on"] = m["name"].lower() not in off
    return out


def run_unpack(path, everything, settings, job):
    job.running, job.error, job.result, job.progress = True, None, None, 0.01
    try:
        _, paths = build.check_setup(settings)
        if not os.path.isdir(paths["work_drive"]):
            raise RuntimeError("The work drive is not mounted. Open DayZ Tools first.")
        r = unpack.unpack(path, paths["work_drive"], everything, job.log, lambda f: setattr(job, "progress", 0.5 * f))
        s = load_settings()
        have = [f.strip() for f in (s.get("asset_folders") or "").replace(";", "\n").split("\n") if f.strip()]
        for f in r["folders"]:
            if f.lower() not in [h.lower() for h in have]:
                have.append(f)
        s["asset_folders"] = "\n".join(have)
        save_settings(s)
        job.log("Rescanning the asset library...")
        assets.scan(paths["work_drive"], have, job.log, lambda f: setattr(job, "progress", 0.5 + 0.5 * f),
                    os.path.join(APP_DIR, "library"))
        job.result = dict(unpack=r)
    except Exception as e:
        job.error = str(e)
        job.log("STOPPED: " + str(e))
    finally:
        job.running = False


def run_package(name, code, settings, job):
    """Get files: everything the built map is made of, in one folder and a zip, with a README."""
    job.running, job.error, job.result, job.progress = True, None, None, 0.01
    try:
        from . import package as _package
        _, paths = build.check_setup(settings)
        paths = dict(paths, output_dir=settings.get("output_dir") or os.path.join(APP_DIR, "output"))
        job.result = _package.make(name, code, settings, paths, job)
        job.progress = 1.0
    except Exception as e:
        job.error = str(e)
        job.log("STOPPED: " + str(e))
    finally:
        job.running = False


def run_harvest(extra, settings, job):
    job.running, job.error, job.result, job.progress = True, None, None, 0.01
    try:
        _, paths = build.check_setup(settings)
        lib = assets.load(APP_DIR)
        if not lib:
            raise RuntimeError("Scan assets first.")
        if extra and extra.lower().endswith((".dze", ".json")):
            r = harvest.import_edit(extra, os.path.join(APP_DIR, "library"), lib, job.log)
            job.log(f"Done. {r['places']} places are now in the library.")
            job.result = dict(harvest=r["places"])
            return
        if extra and os.path.isdir(extra) and not unpack.find_pbos(extra):
            n = 0
            for dp, _, files in os.walk(extra):  # a folder of editor files
                for fn in sorted(files):
                    if fn.lower().endswith((".dze", ".json")):
                        try:
                            n = harvest.import_edit(os.path.join(dp, fn), os.path.join(APP_DIR, "library"), lib, job.log)["places"]
                        except RuntimeError as e:
                            job.log(f"{fn}: skipped ({e})")
            if not n:
                raise RuntimeError("No usable editor files were found in that folder.")
            job.log(f"Done. {n} places are now in the library.")
            job.result = dict(harvest=n)
            return
        if extra and not extra.lower().endswith(".wrp"):
            # a mod folder or a .pbo: take the world file out of it first
            worlds = unpack.extract_worlds(extra, os.path.join(APP_DIR, "cache", "worlds"), job.log)
            if not worlds:
                raise RuntimeError("No world file was found in that mod. It may not be a map, or its files may be protected.")
        else:
            worlds = [extra] if extra else harvest.find_worlds(paths["work_drive"])
        if not worlds:
            raise RuntimeError("No packed world files were found under " + os.path.join(paths["work_drive"], "DZ", "worlds") + ". Paste the path of a .wrp file instead.")
        job.log("Learning from: " + ", ".join(os.path.basename(w) for w in worlds))
        r = harvest.harvest(worlds, os.path.join(APP_DIR, "library"), lib, job.log, lambda f: setattr(job, "progress", f))
        job.log(f"Done. {r['places']} places are now in the library.")
        job.result = dict(harvest=r["places"])
    except Exception as e:
        job.error = str(e)
        job.log("STOPPED: " + str(e))
    finally:
        job.running = False


def places_summary():
    out = {}
    pipeline.real_places()
    if pipeline._PLACES.get("stale"):
        return {"OUT OF DATE: press Learn places from maps again (older Atlas read many models wrong)": 1}
    for p in pipeline.real_places():
        k = p["kind"] if "ground" in p else "OUT OF DATE: press Learn again"
        out[k] = out.get(k, 0) + 1
    return out


def public_settings(s):
    key = s.get("api_key") or ""
    return dict(has_key=bool(key), key_hint=("..." + key[-4:]) if len(key) > 8 else "",
                model=s.get("model") or "claude-sonnet-5-5",
                output_dir=s.get("output_dir") or os.path.join(APP_DIR, "output"),
                mod_share=int(s.get("mod_share", 50)), mod_trees=bool(s.get("mod_trees")),
                bundle_mods=bool(s.get("bundle_mods", not _dirs.FROZEN)), author=s.get("author") or "",
                sign_mods=s.get("sign_mods", True) is not False, fast_pack=s.get("fast_pack", True) is not False,
                server_mission=s.get("server_mission", True) is not False, own_window=s.get("own_window") is True, edits_follow_slope=s.get("edits_follow_slope") is True, edits_fit_land=s.get("edits_fit_land") is True,
                asset_folders=s.get("asset_folders") or "", work_drive=s.get("work_drive") or "P:\\", tools_dir=s.get("tools_dir") or "", game_dir=s.get("game_dir") or "")


# What the free public map generator leaves out: the AI planner, the 3D Studio and Architect hand-off, map wipes,
# learning places from other maps, and painting by hand. It shapes land, ground and trees from its own settings.
_PRIVATE = ("/studio", "/api/studio", "/api/plan", "/api/wipe", "/api/harvest", "/api/places", "/api/paint", "/api/tile")


def _private_only(path):
    return any(path == p or path.startswith(p + "/") for p in _PRIVATE)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200, ctype="application/json", cache=False):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        data = json.loads(self.rfile.read(n).decode() or "{}") if n else {}
        if not isinstance(data, dict):
            raise ValueError("Atlas did not understand that request.")
        return data

    def do_GET(self):
        """Never drop the connection on a bad request: answer with a plain message the page can show."""
        try:
            return self._do_get()
        except (BrokenPipeError, ConnectionError):
            return None
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, OSError, struct.error) as e:
            try:
                return self._send(dict(error=str(e) or type(e).__name__), 400)
            except Exception:
                return None

    def _do_get(self):
        path = self.path.split("?")[0]
        if _dirs.PUBLIC and _private_only(path):
            return self._send(dict(error="Not part of this version of Atlas."), 404)
        if path in ("/", "/index.html"):
            with open(os.path.join(HERE, "ui", "public.html" if _dirs.PUBLIC else "index.html"), "rb") as f:
                return self._send(f.read(), ctype="text/html; charset=utf-8")
        if path == "/studio":
            with open(os.path.join(HERE, "ui", "studio.html"), "rb") as f:
                return self._send(f.read(), ctype="text/html; charset=utf-8")
        if path == "/favicon.ico" or path.startswith("/ui/"):
            # the program's own bundled files (scripts, styles, pictures); names are checked, nothing else is served
            import re as _re
            rel = "favicon.ico" if path == "/favicon.ico" else path[4:]
            kinds = {"js": "text/javascript", "css": "text/css", "png": "image/png", "ico": "image/x-icon"}
            ext = rel.rsplit(".", 1)[-1].lower()
            if not _re.fullmatch(r"(images/)?[A-Za-z0-9_.\-]+", rel) or ".." in rel or ext not in kinds:
                return self._send(dict(error="not found"), 404)
            try:
                with open(os.path.join(HERE, "ui", *rel.split("/")), "rb") as f:
                    return self._send(f.read(), ctype=kinds[ext], cache=True)
            except OSError:
                return self._send(dict(error="not found"), 404)
        if path in ("/api/studio/library", "/api/studio/placed"):
            if path.endswith("library"):
                lib = assets.load(APP_DIR) or {}
                rows = [[m["p"], m.get("cat") or "other"] + [round(float(v), 2) for v in list(m["min"]) + list(m["max"])]
                        for m in lib.get("models") or [] if m.get("min") and m.get("max")]
                return self._send(dict(models=rows), cache=True)
            cls_ = painter._cls(parse_qs(urlparse(self.path).query).get("cls", [""])[0])
            return self._send(dict(items=edits.placed(cls_), changes=edits.overrides(cls_)))
        if path == "/api/studio/mesh":
            from . import meshes
            st_ = load_settings()
            rel = parse_qs(urlparse(self.path).query).get("p", [""])[0]
            data = meshes.mesh_bytes([st_.get("work_drive") or "P:\\", os.path.join(APP_DIR, "mods_src")], rel,
                                     os.path.join(APP_DIR, "cache", "shapes"))
            if data is None:
                return self._send(dict(error="no true shape for this model"), 404)
            return self._send(data, ctype="application/octet-stream", cache=True)
        if path == "/api/studio/baked":
            cls_ = parse_qs(urlparse(self.path).query).get("cls", [""])[0]
            try:
                return self._send(studio.baked(load_settings(), cls_, assets.load(APP_DIR)), ctype="application/octet-stream")
            except (OSError, ValueError) as e:
                return self._send(dict(error=str(e)), 400)
        if path == "/api/studio/shapetest":
            # a health check: how many of the library's models can be drawn in their true shape
            import random
            import time as _t
            from . import meshes
            st_ = load_settings()
            lib = (assets.load(APP_DIR) or {}).get("models") or []
            n = max(1, min(400, int(parse_qs(urlparse(self.path).query).get("n", ["120"])[0])))
            pick = random.Random(7).sample(lib, min(n, len(lib)))
            ok, bad, t0, vers = 0, [], _t.time(), {}
            roots = [st_.get("work_drive") or "P:\\", os.path.join(APP_DIR, "mods_src")]
            for m in pick:
                got = meshes.shape(roots, m["p"])
                if got:
                    ok += 1
                    vers[got[3]] = vers.get(got[3], 0) + 1
                elif len(bad) < 25:
                    bad.append(m["p"])
            return self._send(dict(tried=len(pick), drawn=ok, kinds=vers, seconds=round(_t.time() - t0, 1), not_drawn=bad))
        if path in ("/api/studio/objects", "/api/studio/plan"):
            cls_ = parse_qs(urlparse(self.path).query).get("cls", [""])[0]
            if path.endswith("objects"):
                return self._send(studio.objects_bytes(load_settings(), cls_), ctype="application/octet-stream")
            return self._send(studio.plan_last(cls_))
        if path == "/api/studio/shapes":
            cls_ = parse_qs(urlparse(self.path).query).get("cls", [""])[0]
            st_ = load_settings()
            info = pipeline.project_info(st_, cls_)
            return self._send(dict(studio.state(cls_), stamp=studio.stamp(st_, cls_), name=info.get("name") or cls_,
                                   island_plan=bool(info.get("island_plan"))))
        if path in ("/api/studio/heights", "/api/studio/picture"):
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            try:
                if path.endswith("heights"):
                    return self._send(studio.heights_bytes(load_settings(), q.get("cls")), ctype="application/octet-stream")
                return self._send(studio.picture_bytes(load_settings(), q.get("cls")), ctype="image/jpeg")
            except (OSError, ValueError) as e:
                return self._send(dict(error=str(e)), 400)
        if path == "/api/ping":
            return self._send(dict(atlas=True, version=pipeline.VERSION))
        if path == "/api/status":
            s = load_settings()
            rows, paths = build.check_setup(s)
            bad = _dirs.ensure()
            if bad:
                rows = [(False, bad)] + rows
            return self._send(dict(version=pipeline.VERSION, windows=sys.platform == "win32",
                                   installed=_dirs.FROZEN, admin=_dirs.is_admin(), data_dir=APP_DIR,
                                   steps=build.setup_steps(s, bool(assets.load(APP_DIR))),
                                   update=dict(UPDATE) or None,
                                   checks=[dict(ok=ok, text=t) for ok, t in rows], settings=public_settings(s),
                                   library=library_summary(), mod_assets=mods_summary(s), places=places_summary(),
                                   types={k: dict(label=v["label"]) for k, v in TYPES.items()},
                                   default_spec=pipeline.default_spec()))
        if path == "/api/projects":
            return self._send(dict(projects=pipeline.saved_projects(load_settings())))
        if path == "/api/mods":
            return self._send(dict(mods=installed_mods(load_settings())))
        if path == "/api/places/real":
            from . import places as _places
            kind = parse_qs(urlparse(self.path).query).get("kind", [""])[0]
            have = pipeline.copyable()
            cards = [_places.real_card(q, have) for q in pipeline.real_places() if q.get("kind") == kind and "ground" in q]
            cards.sort(key=lambda c: (c["awkward"], c["map"], -c["buildings"]))
            return self._send(dict(places=cards))
        if path == "/api/places":
            from . import places as _places
            files = [dict(file=f["file"], error=f["error"], left_out=f["left_out"],
                          places=[dict(_places.card(q), id=q["id"]) for q in f["places"]]) for f in _places.library()]
            return self._send(dict(files=files, folder=_places.LIB_DIR, library=_places.real_counts(pipeline.real_places())))
        if path in ("/api/paint", "/api/tile"):
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            try:
                if path == "/api/tile":
                    cover = q.get("layer") == "cover"
                    return self._send(painter.tile_bytes(load_settings(), q.get("cls"), q.get("z"), q.get("x"), q.get("y"), cover),
                                      ctype="image/png" if cover else "image/jpeg", cache=True)
                st = load_settings()
                info, state = painter.prepare(st, q.get("cls"))
                out = dict(tiles=info, preparing=state)
                if info:
                    out.update(painter.load(st, q.get("cls")))
                return self._send(out)
            except (OSError, ValueError) as e:
                return self._send(dict(error=str(e)), 400)
        if path == "/api/wipe/profiles":
            from . import wipe
            return self._send(dict(profiles=wipe.profiles(), shapes=list(terrain.STYLES), mountains=list(terrain.MOUNTAINS),
                                   coasts=list(terrain.COASTS), biomes=list(pipeline.BIOMES) + ["mixed"]))
        if path == "/api/wipe/list":
            from . import wipe
            prof = parse_qs(urlparse(self.path).query).get("profile", [""])[0]
            return self._send(dict(rounds=wipe.listing(prof)))
        if path == "/api/wipe/card":
            from . import wipe
            rel = parse_qs(urlparse(self.path).query).get("p", [""])[0]
            full = wipe.card_path(rel)
            if not full:
                return self._send(dict(error="not found"), 404)
            with open(full, "rb") as f:
                return self._send(f.read(), ctype="image/png")
        if path == "/api/job":
            since = 0
            if "since=" in self.path:
                try:
                    since = int(self.path.split("since=")[1].split("&")[0])
                except ValueError:
                    pass
            return self._send(JOB.state(since))
        self._send(dict(error="not found"), 404)

    def do_POST(self):
        """Never drop the connection on a bad request: answer with a plain message the page can show."""
        try:
            return self._do_post()
        except (BrokenPipeError, ConnectionError):
            return None
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, OSError, struct.error) as e:
            try:
                return self._send(dict(error=str(e) or type(e).__name__), 400)
            except Exception:
                return None

    def _do_post(self):
        if self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
            return self._send(dict(error="forbidden"), 403)
        if _dirs.PUBLIC and _private_only(self.path.split("?")[0]):
            return self._send(dict(error="Not part of this version of Atlas."), 404)
        if self.path.startswith("/api/studio/changes"):
            try:
                cls = painter._cls(parse_qs(urlparse(self.path).query).get("cls", [""])[0])
                return self._send(dict(ok=True, saved=edits.save_overrides(cls, self._body().get("changes"))))
            except (OSError, ValueError, KeyError, TypeError) as e:
                return self._send(dict(error=str(e)), 400)
        if self.path.startswith("/api/studio/placed"):
            try:
                cls = painter._cls(parse_qs(urlparse(self.path).query).get("cls", [""])[0])
                return self._send(dict(ok=True, saved=edits.save_placed(cls, self._body().get("items"))))
            except (OSError, ValueError, KeyError, TypeError) as e:
                return self._send(dict(error=str(e)), 400)
        if self.path.startswith("/api/studio/shapes") or self.path.startswith("/api/studio/lock"):
            try:
                q = parse_qs(urlparse(self.path).query)
                cls = q.get("cls", [""])[0]
                if self.path.startswith("/api/studio/lock") and q.get("clear", ["0"])[0] == "1":
                    return self._send(studio.clear(cls))
                if self.path.startswith("/api/studio/lock"):
                    return self._send(studio.set_lock(cls, q.get("on", ["0"])[0] == "1"))
                return self._send(studio.save_shapes(cls, self._body().get("shapes")))
            except (OSError, ValueError) as e:
                return self._send(dict(error=str(e)), 400)
        if self.path.startswith("/api/studio/save"):
            try:
                cls = parse_qs(urlparse(self.path).query).get("cls", [""])[0]
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                return self._send(studio.save(load_settings(), cls, raw))
            except (OSError, ValueError) as e:
                return self._send(dict(error=str(e)), 400)
        try:
            data = self._body()
            path = self.path
            if path == "/api/plan":
                spec, notes = planner.make_plan(str(data.get("prompt") or ""), load_settings(),
                                                pipeline.clean_spec(data.get("spec") or {}))
                return self._send(dict(spec=pipeline.clean_spec(spec), notes=notes))
            if path == "/api/option":
                with LOCK:
                    return self._send(pipeline.option(data.get("spec") or {}, int(data.get("seed") or 1),
                                                      int(data.get("px") or 640)))
            if path == "/api/places/upload":
                import base64
                from . import places as _places
                try:
                    _places.save_upload(str(data.get("name") or ""), base64.b64decode(str(data.get("data") or "")))
                except (ValueError, OSError) as e:
                    return self._send(dict(error=str(e)), 400)
                return self._send(dict(ok=True))
            if path == "/api/places/remove":
                from . import places as _places
                return self._send(dict(removed=_places.remove(str(data.get("file") or ""))))
            if path == "/api/places/draw":
                from . import places as _places
                counts = data.get("counts") if isinstance(data.get("counts"), dict) else {}
                skip = [(str(k.get("map")), k.get("x"), k.get("z")) for k in (data.get("skip") or []) if isinstance(k, dict)]
                picks, short = _places.draw(pipeline.real_places(), counts, int(data.get("seed") or 1), skip, pipeline.copyable())
                return self._send(dict(picks=picks, short=short))
            if path == "/api/wipe/profiles":
                from . import wipe
                if isinstance(data.get("profiles"), dict):
                    wipe.save_profiles(data["profiles"])
                return self._send(dict(profiles=wipe.profiles()))
            if path == "/api/wipe/make":
                from . import wipe
                if JOB.running:
                    return self._send(dict(error="Atlas is busy with another job. Wait until it says Done."), 409)
                JOB.lines, JOB.error, JOB.result, JOB.progress = [], None, None, 0.0

                def make(prof, n):
                    folders = wipe.candidates(prof, n, log=JOB.log, job=JOB)
                    JOB.result = dict(candidates=folders)
                    JOB.log(f"Done: {len(folders)} candidate{'s' if len(folders) != 1 else ''} ready.")
                _run_job(make, str(data.get("profile") or "weekly"), max(1, min(int(data.get("n") or 3), 8)))
                return self._send(dict(started=True))
            if path == "/api/wipe/build":
                from . import wipe
                if JOB.running:
                    return self._send(dict(error="A build is already running."), 409)
                full = wipe.card_path(str(data.get("p") or ""), want="spec.json")
                if not full:
                    return self._send(dict(error="That candidate was not found."), 404)
                with open(full, encoding="utf-8") as f:
                    sp = json.load(f)["spec"]
                JOB.lines = []
                _run_job(pipeline.run_build, sp, load_settings(), JOB)
                return self._send(dict(started=True))
            if path == "/api/build":
                if JOB.running:
                    return self._send(dict(error="A build is already running."), 409)
                JOB.lines = []
                _run_job(pipeline.run_build, data.get("spec") or {}, load_settings(), JOB)
                return self._send(dict(started=True))
            if path == "/api/rebuild":
                if JOB.running:
                    return self._send(dict(error="A build is already running."), 409)
                st = load_settings()
                sp = pipeline.saved_spec(st, str(data.get("cls") or ""), data.get("ground"))
                JOB.lines = []
                _run_job(pipeline.run_build, sp, st, JOB)
                return self._send(dict(started=True))
            if path == "/api/paint":
                n = painter.save(data.get("cls"), data.get("marks"))
                return self._send(dict(saved=n))
            if path == "/api/mapimage":
                files = pipeline.map_image(load_settings(), data.get("cls"))
                if hasattr(os, "startfile"):
                    os.startfile(os.path.dirname(files[0]))  # noqa: the app's own output folder
                return self._send(dict(files=files))
            if path == "/api/rename":
                if JOB.running:
                    return self._send(dict(error="Wait for the running build to finish first."), 409)
                JOB.lines, JOB.error, JOB.result, JOB.running = [], None, None, True
                _run_job(pipeline.rename_project, load_settings(), str(data.get("cls") or ""),
                                                                      str(data.get("name") or ""), JOB)
                return self._send(dict(started=True))
            if path == "/api/remove":
                if JOB.running:
                    return self._send(dict(error="Wait for the running build to finish first."), 409)
                return self._send(dict(removed=pipeline.remove_project(load_settings(), data.get("cls"))))
            if path == "/api/scan":
                if JOB.running:
                    return self._send(dict(error="Something is already running."), 409)
                JOB.lines = []
                _run_job(run_scan, load_settings(), JOB)
                return self._send(dict(started=True))
            if path == "/api/harvest":
                if JOB.running:
                    return self._send(dict(error="Something is already running."), 409)
                JOB.lines = []
                _run_job(run_harvest, str(data.get("path") or "").strip().strip('"'), load_settings(), JOB)
                return self._send(dict(started=True))
            if path == "/api/unpack":
                if JOB.running:
                    return self._send(dict(error="Something is already running."), 409)
                target = str(data.get("path") or "").strip().strip('"')
                if not target or not os.path.exists(target):
                    return self._send(dict(error="That path does not exist."), 400)
                JOB.lines = []
                _run_job(run_unpack, target, bool(data.get("everything")), load_settings(), JOB)
                return self._send(dict(started=True))
            if path == "/api/quit":
                if JOB.running and not data.get("force"):
                    return self._send(dict(error="A build is still running. Wait for it to finish, or quit anyway and lose it."), 409)
                threading.Timer(0.4, lambda: os._exit(0)).start()
                return self._send(dict(ok=True))
            if path == "/api/package":
                if JOB.running:
                    return self._send(dict(error="Something is still running. Wait for it to finish."), 409)
                nm = str(data.get("name") or "").strip()
                if not nm:
                    return self._send(dict(error="The map needs a name."), 400)
                JOB.lines = []
                _run_job(run_package, nm, str(data.get("code") or "")[:20000], load_settings(), JOB)
                return self._send(dict(started=True))
            if path == "/api/openfolder":
                target = {"data": APP_DIR, "output": load_settings().get("output_dir") or os.path.join(APP_DIR, "output")}.get(data.get("what"))
                if target and os.path.isdir(target) and hasattr(os, "startfile"):
                    os.startfile(target)  # noqa: the app's own folders
                    return self._send(dict(ok=True))
                return self._send(dict(error="That folder does not exist yet."), 400)
            if path == "/api/settings":
                s = load_settings()
                for k in ("bundle_mods", "sign_mods", "fast_pack", "server_mission", "own_window", "edits_follow_slope", "edits_fit_land"):
                    if k in data:
                        s[k] = bool(data[k])
                if "author" in data:
                    s["author"] = str(data["author"]).strip()[:60]
                for k in ("model", "output_dir", "work_drive", "tools_dir", "game_dir", "asset_folders"):
                    if k == "asset_folders" and k in data:
                        s[k] = str(data[k]); continue
                    if k in data:
                        s[k] = str(data[k]).strip()
                if "mods_off" in data:
                    s["mods_off"] = [str(x) for x in data["mods_off"]][:200]
                if "mod_share" in data:
                    s["mod_share"] = max(0, min(100, int(data["mod_share"])))
                if "mod_trees" in data:
                    s["mod_trees"] = bool(data["mod_trees"])
                if data.get("api_key"):
                    s["api_key"] = str(data["api_key"]).strip()
                if data.get("clear_key"):
                    s.pop("api_key", None)
                save_settings(s)
                return self._send(dict(settings=public_settings(s)))
            if path == "/api/open":
                r = JOB.result or {}
                if data.get("what") == "play":
                    st = load_settings()
                    out_dir = st.get("output_dir") or os.path.join(APP_DIR, "output")
                    r = dict(r, play=os.path.join(out_dir, "Play-" + os.path.basename(str(data.get("cls") or "")) + ".bat"))
                if data.get("what") in ("lots", "output", "mission", "keys") and data.get("cls"):
                    out_dir = load_settings().get("output_dir") or os.path.join(APP_DIR, "output")
                    cls_ = painter._cls(data.get("cls"))
                    r = dict(r, lots=os.path.join(out_dir, cls_ + "-building-lots.txt"), output=out_dir,
                             mission=os.path.join(out_dir, "Missions", "dayzOffline." + cls_), keys=os.path.join(APP_DIR, "keys"))
                if data.get("what") == "roles":
                    r = dict(r, roles=os.path.join(APP_DIR, "library", roles.SHEET))
                target = {"lots": r.get("lots"), "mission": r.get("mission") if data.get("cls") else None, "keys": r.get("keys"), "roles": r.get("roles"), "play": r.get("play"), "launcher": r.get("launcher"), "output": r.get("output"), "project": r.get("project"),
                          "log": r.get("log"), "locations": r.get("locations")}.get(data.get("what"))
                if target and os.path.exists(target) and hasattr(os, "startfile"):
                    os.startfile(target)  # noqa: only paths this app created
                    return self._send(dict(ok=True))
                return self._send(dict(error="Nothing to open yet."), 400)
            self._send(dict(error="not found"), 404)
        except Exception as e:
            self._send(dict(error=str(e)), 500)


def remote_loop():
    """Lets a helper drive Atlas through files in the remote folder: drop command.json, read status.json.
    Commands: {"do": "harvest"} | {"do": "build", "prompt": "...", "seed": 5, "spec": {...}} | {"do": "play"}
    | {"do": "build_given", "name": "SelvaRail"} (a map designed outside Atlas, see pipeline.given_world)."""
    import time
    d = os.path.join(APP_DIR, "remote")
    os.makedirs(d, exist_ok=True)
    cmd_path, st_path = os.path.join(d, "command.json"), os.path.join(d, "status.json")
    note = ""
    while True:
        try:
            if os.path.isfile(cmd_path) and not JOB.running:
                with open(cmd_path, encoding="utf-8-sig") as f:
                    cmd = json.load(f)
                os.remove(cmd_path)
                do = cmd.get("do")
                note = f"ran {do} at {time.strftime('%H:%M:%S')}"
                if do == "harvest":
                    JOB.lines = []
                    _run_job(run_harvest, str(cmd.get("path") or ""), load_settings(), JOB)
                elif do == "build":
                    st = load_settings()
                    base = pipeline.default_spec()
                    base.update(cmd.get("spec") or {})
                    spec, notes = planner.make_plan(str(cmd.get("prompt") or ""), st, pipeline.clean_spec(base))
                    spec = pipeline.clean_spec(spec)
                    for k in ("name", "size_m", "copy_real", "regenerate_locations"):
                        if k in (cmd.get("spec") or {}):
                            spec[k] = cmd["spec"][k]
                    spec["seed"] = int(cmd.get("seed") or 1)
                    spec["prompt"] = str(cmd.get("prompt") or "")
                    spec = pipeline.clean_spec(spec)
                    spec["regenerate_locations"] = True
                    JOB.lines = [f"[remote] plan notes: {'; '.join(notes)}"]
                    _run_job(pipeline.run_build, spec, st, JOB)
                elif do == "build_given":
                    # a map designed outside Atlas: settings from projects/<name>/given.json, land and objects beside it.
                    # "like" copies another built map's land settings (forest, ground, biome) so it looks like that map.
                    st = load_settings()
                    cls = pipeline.export.class_name(str(cmd.get("name") or ""))
                    with open(pipeline.given_files(cls)[2], encoding="utf-8") as f:
                        g = json.load(f)
                    base = pipeline.default_spec()
                    like = str(g.get("like") or "")
                    if like:
                        try:
                            old = pipeline.saved_spec(st, like)
                            base["terrain"].update(old.get("terrain") or {})
                            for k in ("seed", "size_m", "no_trees", "rock_scale"):
                                if k in old:
                                    base[k] = old[k]
                        except Exception as e:
                            note = f"could not read the settings of {like}: {e}"
                    base["terrain"].update(g.get("terrain") or {})
                    for k, v in (g.get("spec") or {}).items():
                        base[k] = v
                    base.update(name=str(g.get("name") or cmd.get("name")), given_land=True, land_only=True, locations=[])
                    base.pop("wild", None)
                    spec = pipeline.clean_spec(base)
                    JOB.lines = [f"[remote] building {spec['name']} from given land and objects"]
                    _run_job(pipeline.run_build, spec, st, JOB)
                elif do == "restart":
                    # start a fresh copy of Atlas (so updated program files are loaded) and end this one
                    import subprocess
                    env = dict(os.environ, ATLAS_NO_BROWSER="1")
                    # its own window on Windows: sharing the old window meant the new copy was closed along
                    # with it when Atlas had been started from the .bat file
                    flags = 0x00000010 if sys.platform == "win32" else 0   # CREATE_NEW_CONSOLE
                    subprocess.Popen([sys.executable, "-m", "atlas"], cwd=APP_DIR, env=env, creationflags=flags)
                    with open(st_path, "w", encoding="utf-8") as f:
                        json.dump(dict(version=pipeline.VERSION, note="restarting", running=False, lines=[]), f)
                    os._exit(0)
                elif do == "mapimage":
                    try:
                        note = "map pictures: " + ", ".join(pipeline.map_image(load_settings(), cmd.get("cls")))
                    except Exception as e:
                        note = f"map picture failed: {e}"
                elif do == "rebuild":
                    st = load_settings()
                    JOB.lines = []
                    _run_job(pipeline.run_build, pipeline.saved_spec(st, str(cmd.get("cls") or ""), cmd.get("ground")), st, JOB)
                elif do == "play":
                    r = JOB.result or {}
                    if r.get("launcher") and hasattr(os, "startfile"):
                        os.startfile(r["launcher"])  # noqa: a launcher this app wrote
                    else:
                        note = "play: nothing built yet"
        except Exception as e:
            note = f"remote error: {e}"
        try:
            with open(st_path, "w", encoding="utf-8") as f:
                json.dump(dict(version=pipeline.VERSION, time=time.strftime("%H:%M:%S"), note=note, running=JOB.running,
                               progress=round(JOB.progress, 3), error=JOB.error, result=JOB.result,
                               places=places_summary(), lines=JOB.lines[-25:]), f, indent=1)
        except OSError:
            pass
        time.sleep(2)


def _start_log():
    """The installed program has no console window: keep what it would have printed in a log file instead."""
    try:
        os.makedirs(APP_DIR, exist_ok=True)
        path = os.path.join(APP_DIR, "atlas_log.txt")
        if os.path.isfile(path) and os.path.getsize(path) > 2_000_000:
            os.replace(path, path + ".old")
        f = open(path, "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = f
        import time
        print(f"\n--- Atlas {pipeline.VERSION} started {time.strftime('%Y-%m-%d %H:%M:%S')} ---")
    except OSError:
        pass


def _message(text):
    """A plain Windows message box, for problems that stop Atlas before its screen can open."""
    if sys.platform == "win32" and _dirs.FROZEN:
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text, "DownBad Atlas", 0x30)
        except Exception:
            pass


def _find_running(port):
    import urllib.request
    for p in range(port, port + 10):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{p}/api/ping", timeout=0.6) as r:
                if json.loads(r.read().decode()).get("atlas"):
                    return f"http://127.0.0.1:{p}/"
        except Exception:
            continue
    return None


def _open(url):
    """Show Atlas as a tab in the default browser. With "own window" switched on in Settings it opens in an Edge or
    Chrome app window instead (off by default: on some PCs that window stays blank).

    The installed program runs as administrator, and a browser started directly by an administrator program shows
    a blank white page. So the browser is started through Windows Explorer instead, which always starts things as
    the ordinary user: first a shortcut to the browser in "app window" form, and if that cannot be made, the
    address itself, which opens in the default browser."""
    if sys.platform == "win32" and _dirs.FROZEN:
        import subprocess
        flags = 0x08000000
        explorer = os.path.join(os.environ.get("SystemRoot") or r"C:\Windows", "explorer.exe")
        roots = [os.environ.get(k) for k in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData")]
        browser = ""
        for rel in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"):
            for root in roots:
                exe = os.path.join(root, rel) if root else ""
                if exe and os.path.isfile(exe) and not browser:
                    browser = exe
        if browser and load_settings().get("own_window") is True:
            try:
                lnk = os.path.join(APP_DIR, "Atlas window.lnk")
                if os.path.isfile(lnk):
                    os.remove(lnk)
                ps = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:ATLAS_LNK);"
                      "$s.TargetPath=$env:ATLAS_BROWSER;$s.Arguments=$env:ATLAS_ARGS;$s.Save()")
                env = dict(os.environ, ATLAS_LNK=lnk, ATLAS_BROWSER=browser, ATLAS_ARGS=f"--app={url} --window-size=1500,950")
                subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", ps],
                               env=env, creationflags=flags, timeout=25, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if os.path.isfile(lnk):
                    subprocess.Popen([explorer, lnk])
                    print("Opened Atlas in its own window (through Explorer).")
                    return
                print("The window shortcut could not be made; opening the default browser instead.")
            except (OSError, subprocess.SubprocessError) as e:
                print(f"Own window failed ({e}); opening the default browser instead.")
        try:
            subprocess.Popen([explorer, url])
            print("Opened Atlas in the default browser (through Explorer).")
            return
        except OSError as e:
            print(f"Explorer could not open the address ({e}).")
    webbrowser.open(url)


def main(port=None, open_browser=True):
    port = port or _dirs.PORT
    frozen = _dirs.FROZEN
    if frozen:
        _start_log()
    if os.environ.get("ATLAS_NO_BROWSER") or "--wait" in sys.argv:
        import time
        time.sleep(2.5)  # restarted: give the old copy a moment to let go of the port
    bad = _dirs.ensure()
    if bad:
        print(bad)
        _message(bad + "\n\nPut the path of a folder you can write to in a file called data_folder.txt next to DownBadAtlas.exe.")
        if frozen:
            return
    migrate_settings()
    if frozen:
        # one copy at a time: if Atlas is already running, show that one instead of starting another
        running = _find_running(port)
        if running:
            _open(running)
            return
    elif os.path.isdir(os.path.join(APP_DIR, "remote")):
        # file-driven helper control, only for a copy run from source that already has a remote folder
        threading.Thread(target=remote_loop, daemon=True).start()
    srv = None
    for p in range(port, port + 10):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", p), Handler)
            break
        except OSError:
            continue
    if srv is None:
        print("Could not open a local port. Close other copies of Atlas and try again.")
        _message(f"Atlas could not start: ports {port} to {port + 9} on this PC are all in use by other programs.")
        return
    if os.environ.get("ATLAS_NO_BROWSER"):
        open_browser = False
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"DownBad Atlas {pipeline.VERSION} is running at {url}\n"
          + ("Use the Quit button in Atlas to close it." if frozen else "Leave this window open while you use it. Close it to quit."))
    print(f"Data folder: {APP_DIR}")
    if frozen:
        threading.Thread(target=check_update, daemon=True).start()
    if open_browser:
        threading.Timer(0.6, lambda: _open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
