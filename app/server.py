import os, sys, threading, subprocess, webbrowser, json, base64, csv, time, traceback
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TRACEVIEW_SAMPLES", HERE.parent / "TGIF_Day6"))
import math

CAL = json.loads((HERE / "calibration.json").read_text("utf8"))


def probability(score):
    z = CAL["slope"] * score + CAL["intercept"]
    return 1 / (1 + math.exp(-max(-700, min(700, z))))


lock = threading.Lock()
MODE = "legacy-ui-1.5" if os.getenv("TRACEVIEW_LEGACY") == "1" else "regions-ui-1.5"
status = "loading"
worker = None
samples = {}
for key, suffix, field in [
    ("edited", "", "edited_file"),
    ("original", "_originals", "original_file"),
]:
    path = DATA / ("validation" + suffix + ".csv")
    if not path.is_file():
        continue
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["coco_id"] in ("25181", "109798") and (DATA / row[field]).is_file():
                samples[key + row["coco_id"]] = DATA / row[field]


def diagnosis(raw, result):
    if not DATA.is_dir():
        return
    import hashlib, io
    from PIL import Image, ImageChops

    key = hashlib.sha256(raw).hexdigest()
    for split in ("training", "validation"):
        path = DATA / (split + ".csv")
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig") as file:
            row = next(
                (r for r in csv.DictReader(file) if r["image_sha256"] == key), None
            )
            if not row:
                continue
        blob = (DATA / row["mask_file"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != row["mask_sha256"]:
            return
        truth = (
            Image.open(io.BytesIO(blob))
            .convert("L")
            .resize((384, 384), Image.Resampling.NEAREST)
            .point(lambda x: 255 if x > 127 else 0)
        )

        def mask(k):
            return Image.open(
                io.BytesIO(base64.b64decode(result[k].split(",")[1]))
            ).convert("L")

        pred = ImageChops.lighter(mask("core"), mask("extra"))
        hit = ImageChops.darker(pred, truth).histogram()[255]
        n = pred.histogram()[255]
        m = truth.histogram()[255]
        result["meta"]["audit"] = dict(
            split=split,
            id=row["coco_id"],
            tp=hit,
            pred=n,
            gt=m,
            f1=2 * hit / max(n + m, 1),
            precision=hit / max(n, 1),
            recall=hit / max(m, 1),
        )
        return


def read():
    global status
    while True:
        line = worker.stdout.readline()
        if not line:
            status = "error"
            raise RuntimeError("模型进程已退出，请查看启动窗口并重启。")
        if line.startswith(b"@"):
            return line[1:].strip()
        print(line.decode("utf8", "replace").strip(), flush=True)


def boot():
    global status, worker
    try:
        worker = subprocess.Popen(
            [sys.executable, "-I", "-B", "-X", "utf8", "-u", str(HERE / "engine.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        if read() != b"ready":
            raise RuntimeError("初始化失败")
        status = "ready"
        print("GPU ready", flush=True)
    except Exception:
        status = "error"
        traceback.print_exc()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, data, typ="application/json", code=200):
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        self.send_response(code)
        for k, v in [
            ("Content-Type", typ),
            ("Content-Length", str(len(data))),
            ("Cache-Control", "no-store"),
            ("X-Content-Type-Options", "nosniff"),
            (
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; frame-ancestors 'none'",
            ),
        ]:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != host:
            return self.send_error(403)
        if self.path == "/":
            html = (HERE / "index.html").read_bytes()
            if len(samples) != 4:
                html = html.replace(
                    b'<select id="sample"', b'<select hidden id="sample"'
                )
            return self.send(html, "text/html; charset=utf-8")
        if self.path == "/status":
            return self.send(dict(status=status, mode=MODE))
        if self.path == "/TraceView.png":
            return self.send((HERE / "TraceView.png").read_bytes(), "image/png")
        if self.path == "/favicon.ico":
            return self.send(b"", "image/x-icon")
        self.send_error(404)

    def do_POST(self):
        if (
            self.headers.get("Host") != host
            or self.headers.get("Origin") != url
            or self.headers.get("X-TraceView") != "1"
        ):
            return self.send_error(403)
        if self.path == "/save":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n < 32 * 1024**2:
                    return self.send(dict(error="导出文件过大。"))
                self.connection.settimeout(15)
                obj = json.loads(self.rfile.read(n))
                images = {
                    k: base64.b64decode(obj[k].split(",")[1], validate=True)
                    for k in ["core", "extra", "overlay"]
                }
                if any(
                    not img.startswith(bytes.fromhex("89504e470d0a1a0a"))
                    for img in images.values()
                ):
                    raise ValueError
                folder = (
                    HERE
                    / "outputs"
                    / (time.strftime("%Y%m%d_%H%M%S") + "_" + os.urandom(3).hex())
                )
                folder.mkdir(parents=True)
                for k, img in images.items():
                    (folder / (k + ".png")).write_bytes(img)
                (folder / "result.json").write_text(
                    json.dumps(obj["meta"], ensure_ascii=False, indent=2),
                    encoding="utf8",
                )
                return self.send(dict(path=str(folder)))
            except Exception:
                return self.send(dict(error="无法保存，请检查目录权限与可用空间。"))
        if self.path == "/stop":
            self.send({})
            threading.Thread(target=server.shutdown).start()
            return
        if self.path != "/detect" and self.path[1:] not in samples:
            return self.send_error(404)
        if status != "ready":
            return self.send(dict(error="模型未就绪，请检查启动窗口。"))
        if not lock.acquire(False):
            return self.send(dict(error="另一张图片正在检测，请稍后再试。"))
        try:
            self.connection.settimeout(20)
            if self.path == "/detect":
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 25 * 1024**2:
                    return self.send(dict(error="文件须小于 25 MB。"))
                raw = self.rfile.read(n)
            else:
                raw = samples[self.path[1:]].read_bytes()
            mirror = self.headers.get("X-TraceView-Mirror") == "1"
            worker.stdin.write((b"!" if mirror else b"") + base64.b64encode(raw) + b"\n")
            worker.stdin.flush()
            result = json.loads(read())
            if "meta" in result:
                meta = result["meta"]
                meta.update(interface="1.5.0", editProbability=probability(meta["screen"]),
                            alertProbabilityThreshold=probability(meta["threshold"]),
                            calibration="SDXL-FR Platt v1", editPrior=CAL["prior"])
            if "meta" in result and not mirror and os.getenv("TRACEVIEW_AUDIT") == "1":
                try:
                    diagnosis(raw, result)
                except Exception:
                    traceback.print_exc()
            self.send(result)
        except Exception:
            traceback.print_exc()
            self.send(dict(error="检测中断，请查看启动窗口。"))
        finally:
            lock.release()


if __name__ == "__main__":
    import urllib.request

    marker = HERE / ".port"
    if marker.exists():
        try:
            old = "http://127.0.0.1:" + str(int(marker.read_text()))
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                old + "/status", timeout=1
            ) as resp:
                state = json.load(resp)
                if state.get("mode") == MODE and state.get("status") in (
                    "ready",
                    "loading",
                ):
                    with urllib.request.build_opener(
                        urllib.request.ProxyHandler({})
                    ).open(old + "/", timeout=1) as page:
                        if b"<title>TraceView SDXL" in page.read(1024):
                            print("Already running", old)
                            if "--quiet" not in sys.argv:
                                webbrowser.open(old)
                            sys.exit(0)
        except (OSError, ValueError):
            pass
    server = ThreadingHTTPServer(
        ("127.0.0.1", int(sys.argv[-1]) if "--port" in sys.argv else 0), Handler
    )
    host = "127.0.0.1:" + str(server.server_port)
    url = "http://" + host
    marker.write_text(str(server.server_port))
    print(url, flush=True)
    threading.Thread(target=boot, daemon=True).start()
    if "--quiet" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if worker and worker.poll() is None:
            worker.terminate()
            worker.wait()
        server.server_close()
