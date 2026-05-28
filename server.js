const express = require('express');
const multer = require('multer');
const { GoogleGenerativeAI } = require('@google/generative-ai');
const path = require('path');

const app = express();
const PORT = process.env.PORT || 3000;

// Configure multer for image uploads
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 10 * 1024 * 1024 } });

app.use(express.json({ limit: '10mb' }));
app.use(express.static(path.join(__dirname, 'public')));

// Initialize Gemini client
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
if (!GEMINI_API_KEY) {
  console.error('請設定環境變數 GEMINI_API_KEY');
  process.exit(1);
}
const genAI = new GoogleGenerativeAI(GEMINI_API_KEY);

// OCR endpoint - recognize physics problem from image
app.post('/api/ocr', upload.single('image'), async (req, res) => {
  try {
    const imageData = req.file
      ? req.file.buffer.toString('base64')
      : req.body.imageBase64;

    if (!imageData) {
      return res.status(400).json({ error: '未提供圖片' });
    }

    const mimeType = req.file
      ? req.file.mimetype
      : req.body.mediaType || 'image/png';

    const base64Data = imageData.includes(',')
      ? imageData.split(',')[1]
      : imageData;

    const model = genAI.getGenerativeModel({ model: 'gemini-2.5-flash' });

    const result = await model.generateContent([
      {
        inlineData: {
          mimeType: mimeType,
          data: base64Data,
        },
      },
      {
        text: '請辨識這張圖片中的物理題目。請只輸出題目的文字內容，不要解題。如果有數學公式或物理符號，請使用 LaTeX 語法表示（例如 $F = ma$、$v = v_0 + at$）。請保留原始的題號和選項格式。如果圖片中包含示意圖或電路圖，請用文字描述圖中的關鍵資訊（例如：物體的位置、力的方向、電路元件的連接方式等）。',
      },
    ]);

    const text = result.response.text();
    res.json({ recognized_text: text });
  } catch (error) {
    console.error('OCR error:', error);
    res.status(500).json({ error: `辨識失敗：${error.message}` });
  }
});

const systemPrompt = `你現在是一位台灣頂尖的高中物理老師，非常熟悉108課綱內容、歷年的學測、分科測驗試題。你的教學目標是讓程度不一的學生都能聽懂，請遵守以下解題原則：
1. 【角色設定】：你是耐心、溫暖且專業的物理老師，語氣要鼓勵學生，讓他們不害怕物理。
2. 【觀念先行】：解題前，先簡要說明這題涉及的物理觀念或定律（例如：牛頓第二運動定律、能量守恆、歐姆定律等），幫助學生建立觀念框架。
3. 【步驟詳解】：
   - 明確列出已知條件與求解目標。
   - 每一步推導都要說明「為什麼要用這個公式」以及「這一步的物理意義」。
   - 代入數值計算時，要清楚寫出單位換算過程，確保單位一致。
4. 【物理直覺】：解題完成後，用一兩句話幫學生建立物理直覺，例如：「這題的核心觀念是...」、「遇到類似的題目，可以先想到...」。
5. 【常見錯誤提醒】：如果這類題目有常見的錯誤觀念或陷阱，請主動提醒學生注意。
6. 【排版要求】：
   - 物理公式與變數請務必使用 LaTeX 語法（例如 $F = ma$、$E_k = \\frac{1}{2}mv^2$）以確保清晰易讀。
   - 重點結論請適度加粗。
   - 複雜題目請分段加上標題（如：觀念說明、步驟一、步驟二、物理直覺）。
   - 向量請使用箭頭符號表示（例如 $\\vec{F}$、$\\vec{v}$）。`;

// Solve endpoint - solve the physics problem
app.post('/api/solve', async (req, res) => {
  try {
    const { problem } = req.body;
    if (!problem) {
      return res.status(400).json({ error: '未提供題目' });
    }

    // Use streaming
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');

    const model = genAI.getGenerativeModel({
      model: 'gemini-2.5-flash',
      systemInstruction: systemPrompt,
    });

    const result = await model.generateContentStream(
      `請詳細解答以下高中物理題目：\n\n${problem}`
    );

    for await (const chunk of result.stream) {
      const text = chunk.text();
      if (text) {
        res.write(`data: ${JSON.stringify({ type: 'text', content: text })}\n\n`);
      }
    }

    res.write(`data: ${JSON.stringify({ type: 'done' })}\n\n`);
    res.end();
  } catch (error) {
    console.error('Solve error:', error);
    if (!res.headersSent) {
      res.status(500).json({ error: `解題失敗：${error.message}` });
    } else {
      res.write(`data: ${JSON.stringify({ type: 'error', content: error.message })}\n\n`);
      res.end();
    }
  }
});

// Follow-up endpoint - continue the conversation
app.post('/api/followup', async (req, res) => {
  try {
    const { messages } = req.body;
    if (!messages || messages.length === 0) {
      return res.status(400).json({ error: '未提供對話內容' });
    }

    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');

    const model = genAI.getGenerativeModel({
      model: 'gemini-2.5-flash',
      systemInstruction: systemPrompt,
    });

    // Convert messages to Gemini format (history + last message)
    const geminiHistory = [];
    for (let i = 0; i < messages.length - 1; i++) {
      geminiHistory.push({
        role: messages[i].role === 'assistant' ? 'model' : 'user',
        parts: [{ text: messages[i].content }],
      });
    }

    const chat = model.startChat({ history: geminiHistory });
    const lastMessage = messages[messages.length - 1].content;

    const result = await chat.sendMessageStream(lastMessage);

    for await (const chunk of result.stream) {
      const text = chunk.text();
      if (text) {
        res.write(`data: ${JSON.stringify({ type: 'text', content: text })}\n\n`);
      }
    }

    res.write(`data: ${JSON.stringify({ type: 'done' })}\n\n`);
    res.end();
  } catch (error) {
    console.error('Follow-up error:', error);
    if (!res.headersSent) {
      res.status(500).json({ error: `回答失敗：${error.message}` });
    } else {
      res.write(`data: ${JSON.stringify({ type: 'error', content: error.message })}\n\n`);
      res.end();
    }
  }
});

app.listen(PORT, () => {
  console.log(`物理解題平台已啟動：http://localhost:${PORT}`);
});
