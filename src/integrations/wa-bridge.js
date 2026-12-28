/**
 * WhatsApp Web Bridge
 *
 * Uses whatsapp-web.js to connect to WhatsApp Web, scan QR code,
 * listen for voice messages, download audio, and emit events as JSON lines.
 *
 * Communication: stdout JSON lines for Python consumption
 * Control: stdin JSON commands from Python
 */

const { Client, LocalAuth } = require('whatsapp-web.js');
const QRCode = require('qrcode-terminal');
const fs = require('fs');
const path = require('path');
const mime = require('mime-types');
const { resolveMessageContext } = require('./message_metadata');
const { sendMessage, tryMarkChatUnread } = require('./message_actions');

const TEMP_DIR = process.env.WA_TEMP_DIR || './temp';
const SESSION_DIR = process.env.WA_SESSION_DIR || './.wa-session';

// Ensure directories exist
[TEMP_DIR, SESSION_DIR].forEach(d => {
    if (!fs.existsSync(d)) fs.mkdirSync(d, { recursive: true });
});

function emit(event, data) {
    const payload = JSON.stringify({ event, data, timestamp: Date.now() });
    console.log(payload);
}

function formatError(err) {
    if (err && typeof err === 'object' && typeof err.message === 'string' && err.message.length > 0) {
        return err.message;
    }

    if (typeof err === 'string') {
        return err;
    }

    try {
        return JSON.stringify(err);
    } catch (_) {
        return String(err);
    }
}

function emitUnreadFailure(chatId, unreadError) {
    if (!unreadError) return;
    emit('status', {
        phase: 'mark_unread_failed',
        chatId,
        error: formatError(unreadError),
    });
}

const client = new Client({
    authStrategy: new LocalAuth({ dataPath: SESSION_DIR }),
    puppeteer: {
        headless: process.env.WA_HEADLESS === 'false' ? false : true,
        args: [
            '--no-sandbox',
            '--disable-setuid-sandbox',
            '--disable-dev-shm-usage',
            '--disable-accelerated-2d-canvas',
            '--no-first-run',
            '--disable-gpu',
        ],
        executablePath: process.env.PUPPETEER_EXECUTABLE_PATH || undefined,
    },
});

emit('startup', {
    headless: process.env.WA_HEADLESS === 'false' ? false : true,
    browser: process.env.PUPPETEER_EXECUTABLE_PATH || 'bundled',
    sessionDir: SESSION_DIR,
});

client.on('qr', (qr) => {
    QRCode.generate(qr, { small: true }, (qrAscii) => {
        emit('qr', { qr, qr_ascii: qrAscii });
    });
});

client.on('authenticated', () => {
    emit('authenticated', {});
});

client.on('loading_screen', (percent, message) => {
    emit('status', { phase: 'loading_screen', percent, message });
});

client.on('change_state', (state) => {
    emit('status', { phase: 'change_state', state });
});

client.on('auth_failure', (msg) => {
    emit('auth_failure', { message: msg });
});

client.on('ready', () => {
    emit('ready', { info: 'WhatsApp Web client ready' });
});

client.on('disconnected', (reason) => {
    emit('disconnected', { reason });
    process.exit(0);
});

client.on('message_create', async (msg) => {
    const { chatId, sender } = resolveMessageContext(msg);

    // Log every message_create so we can debug self-messages
    emit('status', {
        phase: 'message_create_debug',
        id: msg.id._serialized,
        from: msg.from,
        sender,
        chatId,
        to: msg.to,
        fromMe: msg.fromMe,
        type: msg.type,
        hasMedia: msg.hasMedia,
    });

    // Check if it's a voice message (PTT = push-to-talk / voice note)
    const isVoice = msg.type === 'ptt' || msg.type === 'audio';
    if (!isVoice) return;

    emit('voice_message', {
        id: msg.id._serialized,
        from: msg.from,
        sender,
        chatId,
        to: msg.to,
        timestamp: msg.timestamp,
        hasMedia: msg.hasMedia,
        type: msg.type,
        fromMe: msg.fromMe,
    });

    try {
        if (!msg.hasMedia) {
            emit('error', { id: msg.id._serialized, error: 'Message has no media' });
            return;
        }

        const media = await msg.downloadMedia();
        if (!media || !media.data) {
            emit('error', { id: msg.id._serialized, error: 'Media download failed' });
            return;
        }

        const ext = mime.extension(media.mimetype) || 'ogg';
        const filename = `${msg.id.id}.${ext}`;
        const filepath = path.join(TEMP_DIR, filename);

        fs.writeFileSync(filepath, Buffer.from(media.data, 'base64'));

        emit('audio_downloaded', {
            messageId: msg.id._serialized,
            filepath,
            mimetype: media.mimetype,
            chatId,
            sender,
        });
    } catch (err) {
        emit('error', { id: msg.id._serialized, error: formatError(err) });
    } finally {
        emitUnreadFailure(chatId, await tryMarkChatUnread(client, chatId));
    }
});

// Handle stdin commands from Python
const readline = require('readline');
const rl = readline.createInterface({ input: process.stdin, output: process.stdout });

rl.on('line', async (line) => {
    try {
        const cmd = JSON.parse(line);

        if (cmd.action === 'send') {
            const { to } = cmd;
            try {
                const { unreadError } = await sendMessage(client, cmd);
                emitUnreadFailure(to, unreadError);
                emit('sent', { to, success: true });
            } catch (err) {
                emit('sent', { to, success: false, error: formatError(err) });
            }
        }

        if (cmd.action === 'status') {
            emit('status', {
                ready: client.info !== undefined,
                info: client.info ? { wid: client.info.wid._serialized } : null,
            });
        }

        if (cmd.action === 'quit') {
            emit('shutdown', {});
            await client.destroy();
            process.exit(0);
        }
    } catch (e) {
        emit('error', { error: 'Invalid command: ' + formatError(e) });
    }
});

// Graceful shutdown
process.on('SIGINT', async () => {
    emit('shutdown', {});
    await client.destroy();
    process.exit(0);
});

process.on('SIGTERM', async () => {
    emit('shutdown', {});
    await client.destroy();
    process.exit(0);
});

client.initialize();
