import "dotenv/config";
import { execFile } from "child_process";
import express from "express";
import fs from "fs/promises";
import os from "os";
import path from "path";
import { fileURLToPath } from "url";
import { promisify } from "util";
import { GoogleGenAI } from "@google/genai";

const execFileAsync = promisify(execFile);

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const isProd = process.env.NODE_ENV === "production";

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: { "User-Agent": "aistudio-build" },
  },
});

const audioAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  apiVersion: "v1beta",
  httpOptions: {
    headers: { "User-Agent": "aistudio-build" },
  },
});

const VALID_PRESETS = new Set([
  "detective",
  "cool_cat",
  "astronaut",
  "chef",
  "tiny_robot",
  "security",
  "janitor",
  "office_worker",
  "nurse",
  "traffic_police",
  "driver",
  "veggie_vendor",
  "egg_vendor",
  "xe_om",
  "director",
  "construction_worker",
  "doctor",
  "student",
  // Animals
  "dog",
  "rabbit",
  "monkey",
  "bear",
  "duck",
  "pig",
  "chicken",
  "tiger",
  // Ghosts & supernatural
  "ghost",
  "jiangshi",
  "skeleton",
  // Family & vehicles
  "wife",
  "husband",
  "horse",
  "motorbike",
  "car",
]);

const VALID_POSES = new Set(["idle", "walk", "run", "shock", "point", "jump", "deadpan", "celebrate"]);
const VALID_EXPRESSIONS = new Set(["normal", "surprised", "angry", "smug", "sad", "happy"]);
const VALID_GESTURES = new Set(["none", "explain", "wave", "shrug", "facepalm", "nod", "suspect", "cheer"]);
const VALID_MARKS = new Set(["none", "exclaim", "question", "sweat", "sparkle", "anger", "hearts"]);
const VALID_CAMERAS = new Set(["wide", "closeup", "dutch", "push_in", "orbit", "low_angle", "shake"]);
const VALID_MOODS = new Set(["noir", "golden", "dramatic_red", "cold_lab", "warm_alley", "storm"]);
const VALID_VFX = new Set(["none", "rain", "sparks", "embers", "smoke", "snow", "confetti", "lightning", "spotlight", "speedlines"]);
const VALID_SFX = new Set(["none", "whoosh", "boom", "ding", "zap", "thunder"]);
const VALID_ENVS = new Set([
  "alley_night",
  "desert_sunset",
  "sci_lab",
  "rooftop_city",
  "mist_forest",
  "park",
  "hospital",
  "morgue",
  "construction_site",
  "city_street",
  "indoor_room",
  "house_front",
  "riverbank",
  "mountain",
  "market",
  "office",
]);
const VALID_VOICES = new Set(["Charon", "Fenrir", "Puck", "Kore", "Zephyr"]);

interface CastInput {
  id: string;
  name: string;
  role: string;
  presetId: string;
}

function clampNum(v: unknown, min: number, max: number, fallback: number): number {
  const n = typeof v === "number" && Number.isFinite(v) ? v : fallback;
  return Math.max(min, Math.min(max, n));
}

function defaultSlots(count: number): { x: number; z: number; flip: boolean }[] {
  if (count === 1) return [{ x: 0, z: 0.2, flip: false }];
  if (count === 2) {
    return [
      { x: -0.68, z: 0.2, flip: false },
      { x: 0.68, z: 0.14, flip: true },
    ];
  }
  return [
    { x: -0.95, z: 0.22, flip: false },
    { x: 0.04, z: -0.06, flip: false },
    { x: 0.96, z: 0.22, flip: true },
  ];
}

function extractJsonObject(text: string): Record<string, unknown> {
  const cleaned = text.trim().replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/i, "").trim();
  try {
    return JSON.parse(cleaned) as Record<string, unknown>;
  } catch {
    const start = cleaned.indexOf("{");
    const end = cleaned.lastIndexOf("}");
    if (start >= 0 && end > start) {
      return JSON.parse(cleaned.slice(start, end + 1)) as Record<string, unknown>;
    }
    throw new Error("AI trả về dữ liệu không đúng định dạng JSON.");
  }
}

function resolveCastActorId(
  requestedRaw: string,
  finalCast: CastInput[],
  seen: Set<string>,
  fallbackId: string
): string {
  const req = requestedRaw.trim();
  const reqLower = req.toLowerCase();
  const norm = (s: string) =>
    s
      .toLowerCase()
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/đ/g, "d")
      .replace(/[^a-z0-9]/g, "");
  const reqNorm = norm(req);

  if (req) {
    // 1. Exact ID match
    const exact = finalCast.find((c) => c.id === req);
    if (exact && !seen.has(exact.id)) return exact.id;

    // 2. Case-insensitive ID or presetId match
    const byIdOrPreset = finalCast.find(
      (c) =>
        !seen.has(c.id) &&
        (c.id.toLowerCase() === reqLower || c.presetId.toLowerCase() === reqLower)
    );
    if (byIdOrPreset) return byIdOrPreset.id;

    // 3. Normalized name / ID / preset match (handles Vietnamese accents & slugs)
    if (reqNorm.length >= 2) {
      const byFuzzy = finalCast.find((c) => {
        if (seen.has(c.id)) return false;
        const nName = norm(c.name);
        const nPreset = norm(c.presetId);
        return (
          nName === reqNorm ||
          nName.includes(reqNorm) ||
          reqNorm.includes(nName) ||
          nPreset === reqNorm ||
          reqNorm.includes(nPreset)
        );
      });
      if (byFuzzy) return byFuzzy.id;
    }
  }

  const firstUnseen = finalCast.find((c) => !seen.has(c.id));
  return firstUnseen?.id || fallbackId;
}

function sanitizeStoryboard(raw: Record<string, unknown>, requestedEnvId: string, fallbackCast: CastInput[]) {
  // Allow up to 8 unique characters across the whole story (1-3 shown per individual shot)
  const rawCastOut = Array.isArray(raw.cast) ? raw.cast.slice(0, 8) : [];
  const seenCastIds = new Set<string>();
  const cast: CastInput[] = [];

  rawCastOut.forEach((item, idx) => {
    const c = (item && typeof item === "object" ? item : {}) as Record<string, unknown>;
    let id = String(c.id || `actor_${idx + 1}`).trim().replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 36);
    if (!id || seenCastIds.has(id)) id = `actor_${idx + 1}`;
    seenCastIds.add(id);
    const presetRaw = String(c.presetId || "").trim();
    const presetId = VALID_PRESETS.has(presetRaw)
      ? presetRaw
      : fallbackCast[idx]?.presetId && VALID_PRESETS.has(fallbackCast[idx].presetId)
        ? fallbackCast[idx].presetId
        : "office_worker";
    cast.push({
      id,
      presetId,
      name: String(c.name || fallbackCast[idx]?.name || `Nhân vật ${idx + 1}`).trim().slice(0, 48),
      role: String(c.role || fallbackCast[idx]?.role || "").trim().slice(0, 140),
    });
  });

  const finalCast = cast.length > 0 ? cast : fallbackCast.slice(0, 8);
  const fallbackId = finalCast[0]?.id || "lead";
  const defaultEnvId = VALID_ENVS.has(String(raw.recommendedEnvId))
    ? String(raw.recommendedEnvId)
    : VALID_ENVS.has(requestedEnvId)
      ? requestedEnvId
      : "city_street";

  const rawShots = Array.isArray(raw.shots) ? raw.shots : [];

  const shots = rawShots.slice(0, 7).map((item, idx) => {
    const s = (item && typeof item === "object" ? item : {}) as Record<string, unknown>;
    const rawActors = Array.isArray(s.actors) ? s.actors : [];
    const seen = new Set<string>();
    const actors: Array<{
      actorId: string;
      pose: string;
      expression: string;
      gesture: string;
      emotionMark: string;
      x: number;
      z: number;
      scale: number;
      flip: boolean;
      isSpeaking: boolean;
    }> = [];

    for (let i = 0; i < Math.min(3, rawActors.length); i++) {
      const a = (rawActors[i] && typeof rawActors[i] === "object" ? rawActors[i] : {}) as Record<string, unknown>;
      const requestedId = String(a.actorId || "");
      const actorId = resolveCastActorId(requestedId, finalCast, seen, fallbackId);
      if (seen.has(actorId)) continue;
      seen.add(actorId);
      const slots = defaultSlots(Math.min(3, Math.max(1, rawActors.length)));
      const slot = slots[actors.length] || { x: 0, z: 0, flip: false };
      actors.push({
        actorId,
        pose: VALID_POSES.has(String(a.pose)) ? String(a.pose) : "idle",
        expression: VALID_EXPRESSIONS.has(String(a.expression)) ? String(a.expression) : "normal",
        gesture: VALID_GESTURES.has(String(a.gesture)) ? String(a.gesture) : "none",
        emotionMark: VALID_MARKS.has(String(a.emotionMark)) ? String(a.emotionMark) : "none",
        x: Number(clampNum(a.x, -1.15, 1.15, slot.x).toFixed(2)),
        z: Number(clampNum(a.z, -0.5, 0.5, slot.z).toFixed(2)),
        scale: Number(clampNum(a.scale, 0.85, 1.08, actors.length === 0 ? 0.96 : 0.92).toFixed(2)),
        flip: typeof a.flip === "boolean" ? a.flip : slot.flip,
        isSpeaking: Boolean(a.isSpeaking),
      });
    }

    if (actors.length === 0) {
      const slots = defaultSlots(Math.min(3, finalCast.length));
      finalCast.slice(0, 3).forEach((c, i) => {
        actors.push({
          actorId: c.id,
          pose: i === 0 ? "point" : "idle",
          expression: i === 0 ? "smug" : "surprised",
          gesture: i === 0 ? "explain" : "none",
          emotionMark: "none",
          x: slots[i].x,
          z: slots[i].z,
          scale: i === 0 ? 0.96 : 0.92,
          flip: slots[i].flip,
          isSpeaking: i === 0,
        });
      });
    }

    const focusRaw = String(s.focusActorId || "");
    const speakerRaw = String(s.speakerActorId || "");
    const matchInShot = (req: string) => {
      if (!req) return null;
      const exact = actors.find((a) => a.actorId === req);
      if (exact) return exact.actorId;
      const matchedGlobal = resolveCastActorId(req, finalCast, new Set<string>(), "");
      if (matchedGlobal && actors.some((a) => a.actorId === matchedGlobal)) {
        return matchedGlobal;
      }
      return null;
    };
    const focusActorId = matchInShot(focusRaw) || actors[0].actorId;
    const speakerActorId = matchInShot(speakerRaw) || focusActorId;
    const focusActor = actors.find((a) => a.actorId === focusActorId) || actors[0];

    actors.forEach((a) => {
      if (a.actorId === speakerActorId) a.isSpeaking = true;
    });

    const shotEnvRaw = String(s.envPresetId || "");
    const shotEnvId = VALID_ENVS.has(shotEnvRaw) ? shotEnvRaw : defaultEnvId;

    const vfxColor = typeof s.vfxColor === "string" && /^#[0-9a-fA-F]{6}$/.test(s.vfxColor)
      ? s.vfxColor
      : "#f59e0b";

    return {
      id: `shot-${Date.now()}-${idx}`,
      duration: Number(clampNum(s.duration, 2.6, 5.5, 3.6).toFixed(1)),
      narration: String(s.narration || "").trim().slice(0, 260) || "Một chuyện bất ngờ vừa xảy ra ngay trước mắt.",
      caption: String(s.caption || "").trim().slice(0, 80) || "TÌNH HUỐNG BẤT NGỜ",
      callout: String(s.callout || "").trim().slice(0, 20),
      envPresetId: shotEnvId,
      characterPose: focusActor.pose,
      characterExpression: focusActor.expression,
      characterX: focusActor.x,
      characterZ: focusActor.z,
      characterScale: focusActor.scale,
      characterFlip: focusActor.flip,
      focusActorId,
      speakerActorId,
      actors,
      cameraPreset: VALID_CAMERAS.has(String(s.cameraPreset)) ? String(s.cameraPreset) : "wide",
      lightingMood: VALID_MOODS.has(String(s.lightingMood)) ? String(s.lightingMood) : "golden",
      vfxType: VALID_VFX.has(String(s.vfxType)) ? String(s.vfxType) : "none",
      vfxIntensity: Number(clampNum(s.vfxIntensity, 0.2, 1.0, 0.6).toFixed(2)),
      vfxColor,
      sfxCue: VALID_SFX.has(String(s.sfxCue)) ? String(s.sfxCue) : "none",
    };
  });

  if (shots.length === 0) {
    throw new Error("AI không trả về cảnh quay hợp lệ.");
  }

  return {
    title: String(raw.title || "Video tách lớp mới").trim().slice(0, 80),
    signOff: String(raw.signOff || "Hết tập.").trim().slice(0, 60),
    recommendedEnvId: shots[0].envPresetId || defaultEnvId,
    cast: finalCast,
    shots,
  };
}

function handleGeminiError(err: unknown, res: express.Response, fallbackMsg: string) {
  const error = err as { status?: number; message?: string };
  const msg = String(error?.message || fallbackMsg);
  const status = typeof error?.status === "number" ? error.status : 500;
  console.error("[Gemini API Error]", status, msg);

  if (status === 403 || (status === 400 && /API_KEY_INVALID|API key/i.test(msg))) {
    res.status(401).json({ error: "Khóa API chưa hợp lệ hoặc chưa được cấu hình trong Settings > Secrets." });
    return;
  }
  if (status === 429 || /RESOURCE_EXHAUSTED|quota/i.test(msg)) {
    res.status(429).json({ error: "Đã chạm giới hạn lượt gọi API. Vui lòng thử lại sau ít phút." });
    return;
  }
  res.status(500).json({ error: fallbackMsg + (msg ? ` (${msg.slice(0, 140)})` : "") });
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "2mb" }));

  app.post("/api/direct", async (req, res) => {
    try {
      const body = (req.body || {}) as {
        characterName?: string;
        characterDescription?: string;
        cast?: Partial<CastInput>[];
        envId?: string;
        envName?: string;
        envDescription?: string;
        storyPrompt?: string;
        tone?: string;
        autoCast?: boolean;
      };

      const rawCast = Array.isArray(body.cast) ? body.cast.slice(0, 8) : [];
      const fallbackCast: CastInput[] =
        rawCast.length > 0
          ? rawCast.map((c, idx) => ({
              id: String(c.id || `cast-${idx}`).slice(0, 40),
              name: String(c.name || `Nhân vật ${idx + 1}`).trim().slice(0, 60),
              role: String(c.role || "").trim().slice(0, 180),
              presetId: String(c.presetId || "detective").slice(0, 40),
            }))
          : [
              {
                id: "lead",
                name: String(body.characterName || "Nhân vật chính").trim().slice(0, 80),
                role: String(body.characterDescription || "").trim().slice(0, 300),
                presetId: "detective",
              },
            ];

      const envId = String(body.envId || "city_street").trim();
      const storyPrompt = String(body.storyPrompt || "").trim().slice(0, 800);
      const tone = String(body.tone || "deadpan_comedy").trim().slice(0, 40);

      if (!storyPrompt) {
        res.status(400).json({ error: "Hãy nhập ngắn gọn ý tưởng câu chuyện trước khi AI dựng cảnh." });
        return;
      }

      if (!process.env.GEMINI_API_KEY) {
        res.status(500).json({ error: "Chưa có GEMINI_API_KEY trên máy chủ. Hãy kiểm tra Settings > Secrets." });
        return;
      }

      const toneLabel =
        tone === "suspense"
          ? "hồi hộp, kịch tính, bí ẩn kiểu phim trinh thám ngắn"
          : tone === "epic"
            ? "hoành tráng, điện ảnh, dồn dập"
            : "hài tỉnh bơ (deadpan), kể chuyện nhanh, bất ngờ kiểu video Shorts triệu view";

      const systemInstruction = [
        "Bạn là đạo diễn AI chuyên dựng video hoạt hình dọc 9:16 kiểu RicksClips3000 tách 3 lớp độc lập: Nhân vật (2D cutout tối đa 3 người cùng lúc mỗi khung hình, toàn bộ truyện có thể có tới 8 nhân vật khác nhau!), Bối cảnh (3D đổi theo TỪNG CẢNH), và Kỹ xảo (VFX).",
        "",
        "KHO MẪU NHÂN VẬT (presetId) BẮT BUỘC CHỌN CHÍNH XÁC TỪ DANH SÁCH NÀY:",
        "[Người & nghề nghiệp]",
        "- security (Anh bảo vệ)",
        "- janitor (Bà lao công)",
        "- office_worker (Nhân viên văn phòng)",
        "- director (Giám đốc)",
        "- wife (Người vợ)",
        "- husband (Người chồng)",
        "- nurse (Cô y tá)",
        "- doctor (Bác sĩ)",
        "- traffic_police (Anh giao thông / CSGT)",
        "- driver (Tài xế lái xe)",
        "- xe_om (Anh xe ôm công nghệ)",
        "- veggie_vendor (Bà bán rau)",
        "- egg_vendor (Ông bán hột vịt lộn)",
        "- construction_worker (Công nhân xây dựng)",
        "- student (Học sinh / Sinh viên)",
        "- chef (Đầu bếp)",
        "- detective (Thám tử)",
        "- tiny_robot (Robot)",
        "- astronaut (Phi hành gia)",
        "[Động vật]",
        "- cool_cat (Con mèo / Mèo sếp)",
        "- dog (Con chó / Chú chó)",
        "- rabbit (Con thỏ)",
        "- monkey (Con khỉ)",
        "- bear (Con gấu)",
        "- duck (Con vịt)",
        "- pig (Con heo / Con lợn)",
        "- chicken (Con gà)",
        "- tiger (Con hổ)",
        "- horse (Con ngựa)",
        "[Xe cộ]",
        "- motorbike (Chiếc xe máy / Xe gắn máy)",
        "- car (Xe ô tô / Xe hơi)",
        "[Ma quái]",
        "- ghost (Con ma trắng bay lơ lửng)",
        "- jiangshi (Cương thi / Ma cương thi dán bùa vàng)",
        "- skeleton (Bộ xương / Ma xương)",
        "",
        "KHO BỐI CẢNH 3D (envPresetId) CHO PHÉP ĐỔI MỖI CẢNH:",
        "city_street (đường phố/ngã tư), park (công viên), hospital (bệnh viện), morgue (nhà xác), construction_site (công trường), indoor_room (trong phòng ở), house_front (trước hiên nhà), office (văn phòng công ty), market (chợ/vỉa hè), riverbank (bờ sông), mountain (núi cao), alley_night (hẻm đêm mưa), desert_sunset (sa mạc), sci_lab (phòng thí nghiệm), rooftop_city (sân thượng phố đêm), mist_forest (rừng thông sương mù).",
        "",
        "QUY TẮC SỐNG CÒN ĐỂ CHUYỂN CẢNH KHỚP ĐÚNG NHÂN VẬT TRONG PROMPT:",
        "1. Liệt kê ĐẦY ĐỦ tất cả nhân vật/động vật/ma quái được nhắc trong prompt vào mảng `cast` (tối đa 8 nhân vật). Mỗi nhân vật dùng `id` ngắn duy nhất (vd: `bao_ve`, `con_cho`, `con_ma`, `y_ta`, `giam_doc`) và `presetId` ĐÚNG LOẠI nhất (vd: nhắc tới chó -> `dog`, ma -> `ghost`, cương thi -> `jiangshi`, bộ xương -> `skeleton`, vịt -> `duck`, bà bán rau -> `veggie_vendor`).",
        "2. Ở TỪNG CẢNH quay, mảng `actors` (1 đến 3 nhân vật) CHỈ ĐƯỢC CHỨA ĐÚNG những nhân vật THỰC SỰ xuất hiện/được nhắc trong lời dẫn `narration` của cảnh đó! Dùng CHÍNH XÁC `actorId` đã khai báo trong `cast`. Khi sang cảnh mới nói tới nhân vật khác, PHẢI THAY `actors` sang đúng `actorId` của nhân vật mới đó, tuyệt đối KHÔNG giữ nhầm nhân vật của cảnh trước!",
        "3. `focusActorId` và `speakerActorId` PHẢI nằm trong `actors` của cảnh đó và khớp đúng nhân vật đang nói hoặc đang được camera nhắc tới. Dùng `cameraPreset` `closeup` hoặc `push_in` khi lia vào một nhân vật cụ thể.",
        "4. Đổi `envPresetId` THEO TỪNG CẢNH cho khớp địa điểm trong `narration` (vd: công viên -> `park`, nhà xác -> `morgue`, bệnh viện -> `hospital`, rừng đêm -> `mist_forest`, bờ sông -> `riverbank`, đường xá -> `city_street`, chợ -> `market`).",
        "5. Xếp vị trí x gọn khung 9:16 (1 người: 0; 2 người: -0.68 và 0.68; 3 người: -0.95, 0.04, 0.95), flip hướng mặt về nhau. Kèm `pose` (idle/walk/run/shock/point/jump/deadpan/celebrate), `gesture` (none/explain/wave/shrug/facepalm/nod/suspect/cheer), `expression` (normal/surprised/angry/smug/sad/happy), `emotionMark` (none/exclaim/question/sweat/sparkle/anger/hearts) rõ ràng!",
        "6. Chọn `lightingMood` (noir/golden/dramatic_red/cold_lab/warm_alley/storm), `vfxType` (none/rain/sparks/embers/smoke/snow/confetti/lightning/spotlight/speedlines), `sfxCue` (none/whoosh/boom/ding/zap/thunder).",
        "7. Dựng 5-6 cảnh liên mạch. CHỈ TRẢ VỀ MỘT OBJECT JSON HỢP LỆ theo cấu trúc:",
        `{"title":"...","signOff":"...","recommendedEnvId":"city_street","cast":[{"id":"con_cho","presetId":"dog","name":"Chú chó Vàng","role":"..."},{"id":"con_ma","presetId":"ghost","name":"Con ma trắng","role":"..."}],"shots":[{"duration":3.5,"envPresetId":"mist_forest","narration":"...","caption":"...","callout":"...","focusActorId":"con_cho","speakerActorId":"con_cho","actors":[{"actorId":"con_cho","pose":"shock","expression":"surprised","gesture":"none","emotionMark":"exclaim","x":-0.68,"z":0.2,"scale":0.96,"flip":false,"isSpeaking":true},{"actorId":"con_ma","pose":"idle","expression":"smug","gesture":"wave","emotionMark":"sparkle","x":0.68,"z":0.14,"scale":0.95,"flip":true,"isSpeaking":false}],"cameraPreset":"closeup","lightingMood":"noir","vfxType":"smoke","vfxIntensity":0.7,"vfxColor":"#67e8f9","sfxCue":"boom"}]}`,
      ].join("\n");

      const prompt = [
        `Phong cách kể chuyện: ${toneLabel}`,
        `Ý tưởng từ người dùng: ${storyPrompt}`,
        "Hãy đưa ĐỦ tất cả nhân vật, động vật và ma quái có trong ý tưởng vào `cast` (tối đa 8 nhân vật). Ở mỗi cảnh chuyển sang nhân vật nào thì `actors`, `focusActorId`, `speakerActorId` và `envPresetId` PHẢI KHỚP CHÍNH XÁC nhân vật và địa điểm đang được kể trong cảnh đó.",
      ].join("\n");

      const interaction = await ai.interactions.create({
        model: "gemini-helium",
        input: prompt,
        system_instruction: systemInstruction,
        generation_config: { thinking_level: "low" },
        response_format: {
          type: "text",
          mime_type: "application/json",
        },
        store: false,
      });

      const rawText = interaction.output_text?.trim();
      if (!rawText) {
        res.status(502).json({ error: "AI chưa trả về kịch bản. Vui lòng thử lại." });
        return;
      }

      const parsed = extractJsonObject(rawText);
      const storyboard = sanitizeStoryboard(parsed, envId, fallbackCast);
      res.json(storyboard);
    } catch (err) {
      handleGeminiError(err, res, "Không thể dựng kịch bản tự động");
    }
  });

  app.post("/api/tts", async (req, res) => {
    try {
      const body = (req.body || {}) as {
        text?: string;
        voice?: string;
        style?: string;
      };

      const text = String(body.text || "").trim().slice(0, 1500);
      if (!text) {
        res.status(400).json({ error: "Không có lời thoại để lồng tiếng." });
        return;
      }

      if (!process.env.GEMINI_API_KEY) {
        res.status(500).json({ error: "Chưa có GEMINI_API_KEY trên máy chủ. Hãy kiểm tra Settings > Secrets." });
        return;
      }

      const voice = VALID_VOICES.has(String(body.voice)) ? String(body.voice) : "Charon";
      const style = String(body.style || "Giọng kể chuyện ngắn trầm ấm, rõ ràng, nhịp nhanh, hơi hài tỉnh bơ")
        .trim()
        .slice(0, 160);

      const interaction = await audioAi.interactions.create({
        model: "gemini-3.8-flash-lite-tts",
        input: [
          {
            type: "text",
            text,
            annotations: [
              {
                type: "speech_metadata",
                style,
              },
            ],
          },
        ],
        response_format: { type: "audio" },
        generation_config: {
          speech_config: [
            {
              language: "vi-VN",
              voice,
            },
          ],
        },
        store: false,
      });

      const audio = interaction.output_audio;
      if (!audio?.data) {
        res.status(502).json({ error: "Dịch vụ lồng tiếng không trả về âm thanh." });
        return;
      }

      res.json({
        audioBase64: audio.data,
        mimeType: audio.mime_type || "audio/wav",
      });
    } catch (err) {
      handleGeminiError(err, res, "Không thể tạo giọng đọc AI");
    }
  });

  // Free Vietnamese speech MP3 generator (no paid API key required)
  // Splits long narration into safe chunks, joins them, and adjusts speed with preserved pitch via ffmpeg.
  const splitTtsChunks = (input: string, maxLen = 155): string[] => {
    const clean = input.replace(/\s+/g, " ").trim();
    if (!clean) return [];
    const parts: string[] = [];
    let rest = clean;
    while (rest.length > maxLen) {
      let cut = -1;
      for (const sep of [". ", "! ", "? ", "; ", ", ", " "]) {
        const idx = rest.lastIndexOf(sep, maxLen);
        if (idx > cut && idx >= 20) {
          cut = idx + (sep === " " ? 0 : 1);
          if (sep !== " ") break;
        }
      }
      if (cut <= 0) cut = maxLen;
      const chunk = rest.slice(0, cut).trim();
      if (chunk) parts.push(chunk);
      rest = rest.slice(cut).trim();
    }
    if (rest) parts.push(rest);
    return parts.slice(0, 12);
  };

  app.post("/api/free-tts", async (req, res) => {
    let tmpDir: string | null = null;
    try {
      const body = (req.body || {}) as { text?: string; rate?: number };
      const text = String(body.text || "").trim().slice(0, 1000);
      const rate = Number(clampNum(body.rate, 0.7, 1.8, 1.2).toFixed(2));
      if (!text) {
        res.status(400).json({ error: "Không có lời thoại để tạo giọng đọc." });
        return;
      }

      const chunks = splitTtsChunks(text);
      if (chunks.length === 0) {
        res.status(400).json({ error: "Lời thoại trống." });
        return;
      }

      const audioBuffers: Buffer[] = [];
      for (const chunk of chunks) {
        const url = `https://translate.google.com/translate_tts?ie=UTF-8&tl=vi&client=tw-ob&q=${encodeURIComponent(chunk)}`;
        const upstream = await fetch(url, {
          headers: {
            "User-Agent":
              "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1",
            Referer: "https://translate.google.com/",
          },
        });
        if (!upstream.ok) {
          throw new Error(`Dịch vụ giọng đọc phản hồi mã ${upstream.status}`);
        }
        const arr = await upstream.arrayBuffer();
        if (arr.byteLength > 0) {
          audioBuffers.push(Buffer.from(arr));
        }
      }

      if (audioBuffers.length === 0) {
        res.status(502).json({ error: "Không nhận được dữ liệu âm thanh." });
        return;
      }

      const combined = Buffer.concat(audioBuffers);
      let finalBuf = combined;
      let rateApplied = false;

      if (Math.abs(rate - 1.0) > 0.02 || audioBuffers.length > 1) {
        try {
          tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "layerclip-tts-"));
          const inPath = path.join(tmpDir, "in.mp3");
          const outPath = path.join(tmpDir, "out.mp3");
          await fs.writeFile(inPath, combined);
          await execFileAsync("ffmpeg", [
            "-y",
            "-loglevel",
            "error",
            "-i",
            inPath,
            "-filter:a",
            `atempo=${rate.toFixed(2)}`,
            "-vn",
            "-ar",
            "44100",
            "-ac",
            "1",
            "-b:a",
            "96k",
            outPath,
          ]);
          finalBuf = await fs.readFile(outPath);
          rateApplied = true;
        } catch (ffErr) {
          console.warn("[free-tts ffmpeg fallback]", (ffErr as Error)?.message);
        }
      } else {
        rateApplied = true;
      }

      res.setHeader("Content-Type", "audio/mpeg");
      res.setHeader("X-TTS-Rate-Applied", rateApplied ? "true" : "false");
      res.setHeader("Cache-Control", "no-store");
      res.send(finalBuf);
    } catch (err) {
      console.error("[free-tts error]", err);
      res.status(502).json({
        error: "Không thể tạo giọng đọc miễn phí lúc này. Vui lòng thử lại sau.",
      });
    } finally {
      if (tmpDir) {
        await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
      }
    }
  });

  if (!isProd) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, "dist");
    app.use(express.static(distPath));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`LayerClip server running on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
