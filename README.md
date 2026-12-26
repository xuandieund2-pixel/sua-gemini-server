---
title: Sua Gemini Server
emoji: 🥛
colorFrom: blue
colorTo: pink
sdk: docker
app_port: 7860
---

# Sữa Gemini Server (cho bé Gạo - Lily Touch ESP32-S3)

Server cầu nối siêu nhẹ kết nối Lily Touch (`xiaozhi-esp32`) trực tiếp với **Google Gemini 2.5 Flash** và giọng nói Tiếng Việt **EdgeTTS** (`vi-VN-HoaiMyNeural`).

## Cấu hình trên Hugging Face Spaces
Vào **Settings → Variables and secrets → New secret**:
- Name: `GEMINI_API_KEY`
- Value: dán Gemini API Key của bạn vào.

Sau khi Space chuyển sang trạng thái **Running**, link OTA của bạn là:
`https://<ten-user>-<ten-space>.hf.space/xiaozhi/ota/`
