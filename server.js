import express from "express";
import multer from "multer";
import path from "node:path";
import fs from "node:fs";
import os from "node:os";
import { fileURLToPath } from "node:url";
import { randomUUID } from "node:crypto";
import { execFile } from "node:child_process";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const app = express();
const PORT = process.env.PORT || 3000;
const uploadDir = path.join(__dirname, "uploads");
const outputDir = path.join(__dirname, "outputs");
fs.mkdirSync(uploadDir, { recursive: true });
fs.mkdirSync(outputDir, { recursive: true });

app.use(express.static(path.join(__dirname, "public")));
const storage = multer.diskStorage({
  destination: uploadDir,
  filename: (_req, _file, cb) => cb(null, `${randomUUID()}.upload`)
});
const upload = multer({
  storage,
  limits: { fileSize: 15 * 1024 * 1024, files: 1 },
  fileFilter: (_req, file, cb) => {
    const allowed = ["image/jpeg", "image/png", "image/webp"];
    cb(allowed.includes(file.mimetype) ? null : new Error("Gunakan JPG, PNG, atau WEBP."), allowed.includes(file.mimetype));
  }
});

app.post("/api/upscale", upload.single("photo"), async (req, res) => {
  if (!req.file) return res.status(400).json({ error: "Foto belum dipilih." });
  const scale = String(req.body.scale || "2");
  if (!["2", "4"].includes(scale)) {
    fs.rmSync(req.file.path, { force: true });
    return res.status(400).json({ error: "Skala hanya 2x atau 4x." });
  }

  const outputPath = path.join(outputDir, `${randomUUID()}_${scale}x.jpg`);
  try {
    // Menjalankan script asli; model AI akan diunduh dan diverifikasi otomatis saat pertama kali.
    await execFileAsync(process.execPath, [
      path.join(__dirname, "upscale.mjs"),
      req.file.path,
      outputPath,
      "--scale", scale,
      "--format", "jpg",
      "--quality", "94",
      "--tile", "128"
    ], { timeout: 10 * 60 * 1000, maxBuffer: 8 * 1024 * 1024 });

    res.download(outputPath, `kael-hd-${scale}x.jpg`, (err) => {
      fs.rmSync(req.file.path, { force: true });
      fs.rmSync(outputPath, { force: true });
      if (err && !res.headersSent) res.status(500).end("Gagal mengirim hasil.");
    });
  } catch (err) {
    fs.rmSync(req.file.path, { force: true });
    fs.rmSync(outputPath, { force: true });
    const detail = err.stderr?.toString().trim() || err.message || "Proses gagal.";
    res.status(500).json({ error: detail.slice(-1200) });
  }
});

app.use((err, _req, res, _next) => {
  res.status(400).json({ error: err.message || "Permintaan tidak valid." });
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`KaeL HD Photo berjalan di http://localhost:${PORT}`);
});
