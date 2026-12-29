const fs = require('fs');
const path = require('path');
const mime = require('mime-types');

const { resolveMessageContext } = require('./message_metadata');
const { sendMessage, tryMarkChatUnread } = require('./message_actions');

function hasErrorMessage(err) {
    return Boolean(
        err &&
            typeof err === 'object' &&
            typeof err.message === 'string' &&
            err.message.length > 0
    );
}

function formatError(err) {
    if (hasErrorMessage(err)) {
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

function isVoiceMessage(msg) {
    return msg.type === 'ptt' || msg.type === 'audio';
}

function emitUnreadFailure(emit, chatId, unreadError) {
    if (!unreadError) {
        return;
    }
    emit('status', {
        phase: 'mark_unread_failed',
        chatId,
        error: formatError(unreadError),
    });
}

async function downloadVoiceMedia(msg) {
    if (!msg.hasMedia) {
        throw new Error('Message has no media');
    }
    const media = await msg.downloadMedia();
    if (!media || !media.data) {
        throw new Error('Media download failed');
    }
    return media;
}

function saveVoiceMedia(msg, media, tempDir) {
    const ext = mime.extension(media.mimetype) || 'ogg';
    const filename = `${msg.id.id}.${ext}`;
    const filepath = path.join(tempDir, filename);
    fs.writeFileSync(filepath, Buffer.from(media.data, 'base64'));
    return filepath;
}

function createMessageCreateHandler({ client, emit, tempDir }) {
    return async (msg) => {
        const { chatId, sender } = resolveMessageContext(msg);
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

        if (!isVoiceMessage(msg)) {
            return;
        }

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
            const media = await downloadVoiceMedia(msg);
            const filepath = saveVoiceMedia(msg, media, tempDir);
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
            emitUnreadFailure(emit, chatId, await tryMarkChatUnread(client, chatId));
        }
    };
}

async function handleSendCommand(cmd, { client, emit }) {
    const { to } = cmd;
    try {
        const { unreadError } = await sendMessage(client, cmd);
        emitUnreadFailure(emit, to, unreadError);
        emit('sent', { to, success: true });
    } catch (err) {
        emit('sent', { to, success: false, error: formatError(err) });
    }
}

function buildStatusPayload(client) {
    return {
        ready: client.info !== undefined,
        info: client.info ? { wid: client.info.wid._serialized } : null,
    };
}

async function handleQuitCommand({ emit, shutdown }) {
    emit('shutdown', {});
    await shutdown();
}

async function dispatchCommand(cmd, deps) {
    if (cmd.action === 'send') {
        await handleSendCommand(cmd, deps);
        return;
    }
    if (cmd.action === 'status') {
        deps.emit('status', buildStatusPayload(deps.client));
        return;
    }
    if (cmd.action === 'quit') {
        await handleQuitCommand(deps);
    }
}

function createCommandHandler({ client, emit, shutdown }) {
    const deps = { client, emit, shutdown };
    return async (line) => {
        try {
            const cmd = JSON.parse(line);
            await dispatchCommand(cmd, deps);
        } catch (e) {
            emit('error', { error: 'Invalid command: ' + formatError(e) });
        }
    };
}

module.exports = {
    createCommandHandler,
    createMessageCreateHandler,
    formatError,
};
