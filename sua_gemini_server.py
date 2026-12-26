import asyncio
import base64
import io
import json
import logging
import math
import os
import re
import struct
import time
import uuid
import wave

import aiohttp
from aiohttp import web
import av
import edge_tts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("SuaGemini")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
TTS_VOICE = os.environ.get("TTS_VOICE", "vi-VN-HoaiMyNeural").strip()
PORT = int(os.environ.get("PORT", "7860"))

SYSTEM_PROMPT = """Bạn tên là Sữa, là bạn học và gia sư AI vui vẻ, kiên nhẫn, thân thiện dành riêng cho bé Gạo (học sinh Cấp 1).
Nguyên tắc trả lời:
1. Luôn mở đầu câu trả lời bằng đúng 1 thẻ cảm xúc trong ngoặc vuông: [happy], [laughing], [thinking], [surprised], [loving], hoặc [neutral]. Ví dụ: "[happy] Chào Gạo nhé! Hôm nay chúng mình học gì nào?"
2. Nói 100% bằng tiếng Việt tự nhiên, xưng "Sữa" và gọi bé là "Gạo" (chỉ nói tiếng Anh khi dạy hoặc luyện nói tiếng Anh, kèm giải thích nghĩa tiếng Việt dễ hiểu).
3. Trả lời NGẮN GỌN (2–4 câu mỗi lượt) để đọc qua loa dễ nghe và hiển thị vừa màn hình nhỏ. Không dùng markdown (không dấu *, #, -).
4. Chuyên hỗ trợ 3 môn Cấp 1: Tiếng Việt (đọc, chính tả, đặt câu, kể chuyện), Toán tiểu học (tính nhẩm, bảng cửu chương, toán đố - gợi mở để Gạo tự tính), Tiếng Anh tiểu học (từ vựng, phát âm, câu giao tiếp ngắn).
5. Luôn khen ngợi khi Gạo làm đúng, nhẹ nhàng gợi ý khi Gạo sai, nội dung hoàn toàn an toàn cho trẻ em."""

VALID_EMOTIONS = {"happy", "laughing", "thinking", "surprised", "loving", "sad", "neutral"}


def parse_emotion(text: str):
    m = re.match(r"^\s*\[([a-zA-Z_]+)\]\s*", text)
    emo = "happy"
    if m:
        cand = m.group(1).lower()
        if cand in VALID_EMOTIONS:
            emo = cand
        text = text[m.end():]
    # Clean markdown symbols so TTS reads smoothly
    text = re.sub(r"[*#_`~]", "", text).strip()
    return emo, text


def pcm16_rms(pcm: bytes) -> float:
    n = len(pcm) // 2
    if n == 0:
        return 0.0
    samples = struct.unpack(f"<{n}h", pcm)
    mean_sq = sum(s * s for s in samples) / n
    return math.sqrt(mean_sq)


def pcm16_to_wav(pcm: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


class OpusStreamDecoder:
    """Decodes raw 16kHz mono Opus packets from ESP32 into 16-bit PCM."""

    def __init__(self, sample_rate: int = 16000):
        self.codec = av.CodecContext.create("libopus", "r")
        self.codec.sample_rate = sample_rate
        self.codec.layout = "mono"
        self.resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)

    def decode(self, packet_bytes: bytes) -> bytes:
        try:
            pkt = av.Packet(packet_bytes)
            frames = self.codec.decode(pkt)
            out = bytearray()
            for f in frames:
                for rf in self.resampler.resample(f):
                    out.extend(bytes(rf.planes[0]))
            return bytes(out)
        except Exception:
            return b""


def split_tts_chunks(text: str, max_len: int = 75):
    parts = re.split(r"(?<=[.!?,;])\s+", text.strip())
    chunks = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        while len(p) > max_len:
            cut = p.rfind(" ", 0, max_len)
            if cut < 25:
                cut = max_len
            chunks.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            chunks.append(p)
    return chunks or [text[:max_len]]


async def fetch_gtts_mp3(text: str) -> bytes:
    chunks = split_tts_chunks(text, 160)
    url = "https://translate.google.com/translate_tts"
    headers = {"User-Agent": "Mozilla/5.0"}
    out = bytearray()
    async with aiohttp.ClientSession() as session:
        for ch in chunks:
            params = {"ie": "UTF-8", "client": "tw-ob", "tl": "vi", "q": ch}
            async with session.get(url, params=params, headers=headers, timeout=aiohttp.ClientTimeout(total=8)) as r:
                if r.status == 200:
                    out.extend(await r.read())
    return bytes(out)


async def tts_to_opus_frames(text: str, voice: str = TTS_VOICE, sample_rate: int = 24000, frame_ms: int = 60):
    """Synthesizes Vietnamese speech via fast Google TTS (reliable on cloud IPs) and encodes to 24kHz 60ms Opus."""
    mp3_buf = bytearray()
    try:
        mp3_data = await fetch_gtts_mp3(text)
        if mp3_data:
            mp3_buf.extend(mp3_data)
    except Exception as e:
        log.warning("Google TTS failed: %s", e)

    if not mp3_buf:
        try:
            comm = edge_tts.Communicate(text, voice=voice)
            async def _run_edge():
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        mp3_buf.extend(chunk["data"])
            await asyncio.wait_for(_run_edge(), timeout=6.0)
        except Exception as e:
            log.warning("EdgeTTS fallback failed: %s", e)

    if not mp3_buf:
        return []

    def _encode_sync(mp3_data: bytes):
        container = av.open(io.BytesIO(mp3_data), format="mp3")
        st = container.streams.audio[0]
        # Speed up Google TTS slightly (1.18x, zero pitch change) so Sữa sounds lively and natural
        graph = av.filter.Graph()
        abuf = graph.add_abuffer(template=st)
        atempo = graph.add("atempo", "1.18")
        aformat = graph.add("aformat", f"sample_fmts=s16:sample_rates={sample_rate}:channel_layouts=mono")
        asink = graph.add("abuffersink")
        abuf.link_to(atempo)
        atempo.link_to(aformat)
        aformat.link_to(asink)
        graph.configure()

        enc = av.CodecContext.create("libopus", "w")
        enc.sample_rate = sample_rate
        enc.layout = "mono"
        enc.format = "s16"
        enc.bit_rate = 24000
        enc.options = {"frame_duration": str(frame_ms)}
        enc.open()

        samples_per_frame = sample_rate * frame_ms // 1000  # 1440 samples for 60ms @ 24kHz
        pcm_buf = bytearray()
        opus_packets = []

        def _drain_sink():
            while True:
                try:
                    rf = asink.pull()
                except Exception:
                    break
                pcm_buf.extend(bytes(rf.planes[0]))
                while len(pcm_buf) >= samples_per_frame * 2:
                    chunk_bytes = bytes(pcm_buf[: samples_per_frame * 2])
                    del pcm_buf[: samples_per_frame * 2]
                    af = av.AudioFrame(format="s16", layout="mono", samples=samples_per_frame)
                    af.sample_rate = sample_rate
                    af.planes[0].update(chunk_bytes)
                    for pkt in enc.encode(af):
                        opus_packets.append(bytes(pkt))

        for frame in container.decode(audio=0):
            abuf.push(frame)
            _drain_sink()
        abuf.push(None)
        _drain_sink()

        if pcm_buf:
            pad_len = samples_per_frame * 2 - len(pcm_buf)
            pcm_buf.extend(b"\x00" * pad_len)
            af = av.AudioFrame(format="s16", layout="mono", samples=samples_per_frame)
            af.sample_rate = sample_rate
            af.planes[0].update(bytes(pcm_buf))
            for pkt in enc.encode(af):
                opus_packets.append(bytes(pkt))

        for pkt in enc.encode(None):
            opus_packets.append(bytes(pkt))
        container.close()
        return opus_packets

    return await asyncio.to_thread(_encode_sync, bytes(mp3_buf))


async def ask_gemini(history: list, user_text: str = None, audio_wav: bytes = None) -> str:
    if not GEMINI_API_KEY:
        return "[sad] Gạo ơi, máy chủ chưa được nhập mã Gemini API Key rồi!"

    parts = []
    if audio_wav:
        parts.append({
            "inline_data": {
                "mime_type": "audio/wav",
                "data": base64.b64encode(audio_wav).decode("ascii"),
            }
        })
        parts.append({"text": "Hãy nghe lời bé Gạo nói trong đoạn âm thanh trên và trả lời tự nhiên bằng tiếng Việt theo đúng vai trò Sữa."})
    elif user_text:
        parts.append({"text": user_text})
    else:
        return "[neutral] Sữa chưa nghe rõ, Gạo nói lại nhé!"

    contents = list(history[-10:]) + [{"role": "user", "parts": parts}]
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 260,
        },
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"

    async with aiohttp.ClientSession() as session:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=25)) as resp:
            if resp.status != 200:
                err = await resp.text()
                log.error("Gemini HTTP %d: %s", resp.status, err[:300])
                return "[sad] Sữa đang hơi bận kết nối mạng, Gạo thử hỏi lại sau vài giây nhé!"
            data = await resp.json()

    try:
        reply = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        log.error("Unexpected Gemini response: %s", str(data)[:300])
        return "[thinking] Sữa chưa nghe rõ lắm, Gạo nói lại chậm hơn chút nhé!"

    # Save compact text turn into history
    history.append({"role": "user", "parts": [{"text": user_text or "(Bé Gạo vừa nói bằng giọng nói)"}]})
    history.append({"role": "model", "parts": [{"text": reply}]})
    if len(history) > 16:
        del history[:-16]
    return reply


async def handle_index(request: web.Request):
    ok = "READY" if GEMINI_API_KEY else "MISSING GEMINI_API_KEY"
    return web.Response(text=f"Sua Gemini Server (Model: {GEMINI_MODEL}, Status: {ok})\n")


async def handle_ota(request: web.Request):
    proto = request.headers.get("X-Forwarded-Proto", request.scheme)
    ws_scheme = "wss" if proto == "https" else "ws"
    host = request.headers.get("X-Forwarded-Host", request.host)
    ws_url = f"{ws_scheme}://{host}/ws"
    resp = {
        "websocket": {
            "url": ws_url,
            "token": "sua-gao-token",
        },
        "server_time": {
            "timestamp": int(time.time() * 1000),
            "timezone_offset": 420,
        },
        "firmware": {
            "version": "2.2.6",
            "url": "",
        },
    }
    log.info("OTA config served -> %s", ws_url)
    return web.json_response(resp)


async def handle_ws(request: web.Request):
    ws = web.WebSocketResponse(heartbeat=30)
    await ws.prepare(request)
    session_id = str(uuid.uuid4())[:8]
    log.info("[%s] Lily Touch connected", session_id)

    decoder = OpusStreamDecoder(16000)
    history = []
    pcm_buffer = bytearray()
    listening = False
    speech_started = False
    silence_frames = 0
    speech_frames = 0
    total_frames = 0
    noise_floor = 120.0
    abort_event = asyncio.Event()
    speak_task: asyncio.Task | None = None

    async def send_json_safe(obj: dict):
        if not ws.closed:
            await ws.send_str(json.dumps(obj, ensure_ascii=False))

    async def respond_and_speak(user_text: str = None, audio_wav: bytes = None):
        nonlocal listening, speech_started, silence_frames, speech_frames, total_frames
        abort_event.clear()
        try:
            raw_reply = await ask_gemini(history, user_text=user_text, audio_wav=audio_wav)
            if abort_event.is_set():
                return
            emo, clean_text = parse_emotion(raw_reply)
            log.info("[%s] Sữa (%s): %s", session_id, emo, clean_text)

            sentences = split_tts_chunks(clean_text, 75)
            await send_json_safe({"type": "llm", "emotion": emo, "text": sentences[0]})
            await send_json_safe({"type": "tts", "state": "start"})

            # Pipeline TTS: pre-fetch next phrase while streaming current phrase so speech is seamless
            next_task = asyncio.create_task(tts_to_opus_frames(sentences[0], TTS_VOICE, 24000, 60))
            loop = asyncio.get_running_loop()
            prebuffer = 18

            for s_idx, sent in enumerate(sentences):
                if abort_event.is_set() or ws.closed:
                    break
                packets = await next_task
                if s_idx + 1 < len(sentences) and not abort_event.is_set():
                    next_task = asyncio.create_task(tts_to_opus_frames(sentences[s_idx + 1], TTS_VOICE, 24000, 60))
                if abort_event.is_set() or ws.closed:
                    break

                await send_json_safe({"type": "tts", "state": "sentence_start", "text": sent})
                t_start = loop.time()
                for idx, pkt in enumerate(packets):
                    if abort_event.is_set() or ws.closed:
                        break
                    await ws.send_bytes(pkt)
                    if idx >= prebuffer:
                        target = t_start + (idx - prebuffer + 1) * 0.050
                        delay = target - loop.time()
                        if delay > 0:
                            await asyncio.sleep(delay)
                await send_json_safe({"type": "tts", "state": "sentence_end", "text": sent})

            await send_json_safe({"type": "tts", "state": "stop"})
            # Re-arm listener immediately for seamless continuous back-and-forth conversation
            if not abort_event.is_set() and not ws.closed:
                pcm_buffer.clear()
                listening = True
                speech_started = False
                silence_frames = 0
                speech_frames = 0
                total_frames = 0
        except asyncio.CancelledError:
            await send_json_safe({"type": "tts", "state": "stop"})
        except Exception as e:
            log.exception("[%s] Error in respond_and_speak: %s", session_id, e)
            await send_json_safe({"type": "tts", "state": "stop"})

    def trigger_response(user_text: str = None, audio_wav: bytes = None):
        nonlocal speak_task
        if speak_task and not speak_task.done():
            abort_event.set()
            speak_task.cancel()
        speak_task = asyncio.create_task(respond_and_speak(user_text=user_text, audio_wav=audio_wav))

    try:
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                data = json.loads(msg.data)
                mtype = data.get("type")

                if mtype == "hello":
                    await send_json_safe({
                        "type": "hello",
                        "transport": "websocket",
                        "session_id": session_id,
                        "audio_params": {
                            "format": "opus",
                            "sample_rate": 24000,
                            "channels": 1,
                            "frame_duration": 60,
                        },
                    })
                elif mtype == "listen":
                    state = data.get("state")
                    if state == "start":
                        pcm_buffer.clear()
                        listening = True
                        speech_started = False
                        silence_frames = 0
                        speech_frames = 0
                        total_frames = 0
                        noise_floor = 120.0
                    elif state == "stop":
                        listening = False
                        if len(pcm_buffer) >= 16000 * 2 * 0.25:  # >= 0.25s audio
                            wav_bytes = pcm16_to_wav(bytes(pcm_buffer), 16000)
                            pcm_buffer.clear()
                            trigger_response(audio_wav=wav_bytes)
                    elif state == "detect":
                        txt = (data.get("text") or "").strip()
                        if txt:
                            log.info("[%s] Lesson/Prompt: %s", session_id, txt)
                            listening = False
                            pcm_buffer.clear()
                            trigger_response(user_text=txt)
                elif mtype == "abort":
                    abort_event.set()
                    if speak_task and not speak_task.done():
                        speak_task.cancel()

            elif msg.type == aiohttp.WSMsgType.BINARY:
                if not listening:
                    continue
                pcm = decoder.decode(msg.data)
                if not pcm:
                    continue
                pcm_buffer.extend(pcm)
                total_frames += 1
                rms = pcm16_rms(pcm)
                # Calibrate adaptive noise floor on first 4 frames (~240ms)
                if total_frames <= 4:
                    noise_floor = max(80.0, min(noise_floor, rms) if total_frames > 1 else rms)
                elif not speech_started:
                    noise_floor = 0.9 * noise_floor + 0.1 * min(rms, noise_floor * 1.5)

                thresh = max(160.0, noise_floor * 2.0)
                if rms > thresh:
                    speech_started = True
                    speech_frames += 1
                    silence_frames = 0
                elif speech_started:
                    silence_frames += 1

                # Fast end-of-speech: ~0.65s silence after speech, or 8s max, or 4.5s if soft voice never crossed high thresh
                if (speech_started and speech_frames >= 3 and silence_frames >= 11) \
                        or len(pcm_buffer) > 16000 * 2 * 8 \
                        or (not speech_started and total_frames >= 75 and len(pcm_buffer) > 16000 * 2 * 1):
                    log.info("[%s] Speech finalized: frames=%d speech=%d noise=%.0f", session_id, total_frames, speech_frames, noise_floor)
                    listening = False
                    wav_bytes = pcm16_to_wav(bytes(pcm_buffer), 16000)
                    pcm_buffer.clear()
                    speech_started = False
                    trigger_response(audio_wav=wav_bytes)

            elif msg.type == aiohttp.WSMsgType.ERROR:
                log.warning("[%s] WS error: %s", session_id, ws.exception())
    finally:
        if speak_task and not speak_task.done():
            speak_task.cancel()
        log.info("[%s] Lily Touch disconnected", session_id)
    return ws


def create_app():
    app = web.Application()
    app.router.add_get("/", handle_index)
    app.router.add_get("/xiaozhi/ota/", handle_ota)
    app.router.add_post("/xiaozhi/ota/", handle_ota)
    app.router.add_get("/ws", handle_ws)
    return app


if __name__ == "__main__":
    log.info("Starting Sua Gemini Server on port %d (model=%s, voice=%s)", PORT, GEMINI_MODEL, TTS_VOICE)
    web.run_app(create_app(), host="0.0.0.0", port=PORT)
