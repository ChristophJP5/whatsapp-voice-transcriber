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
const readline = require('readline');

const { createCommandHandler, createMessageCreateHandler } = require('./bridge_handlers');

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

const messageCreateHandler = createMessageCreateHandler({
    client,
    emit,
    tempDir: TEMP_DIR,
});
client.on('message_create', messageCreateHandler);

// Handle stdin commands from Python
const rl = readline.createInterface({ input: process.stdin, output: process.stdout });

async function shutdown() {
    await client.destroy();
    process.exit(0);
}

rl.on('line', createCommandHandler({ client, emit, shutdown }));

// Graceful shutdown
process.on('SIGINT', async () => {
    emit('shutdown', {});
    await shutdown();
});

process.on('SIGTERM', async () => {
    emit('shutdown', {});
    await shutdown();
});

client.initialize();
