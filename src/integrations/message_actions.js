function buildSendOptions({ replyTo, messageId, quotedMessageId } = {}) {
    const quoted = replyTo || messageId || quotedMessageId;
    const options = { sendSeen: false };
    if (quoted) {
        options.quotedMessageId = quoted;
    }
    return options;
}

async function tryMarkChatUnread(client, chatId) {
    if (!client || typeof client.markChatUnread !== 'function') {
        return new Error('client.markChatUnread is not available');
    }
    if (!chatId) {
        return new Error('chatId is required to mark a chat unread');
    }
    try {
        await client.markChatUnread(chatId);
        return null;
    } catch (err) {
        return err;
    }
}

async function sendMessage(client, cmd) {
    if (!client || typeof client.sendMessage !== 'function') {
        throw new Error('client.sendMessage is not available');
    }
    if (!cmd || !cmd.to) {
        throw new Error('send command needs a recipient');
    }
    if (typeof cmd.text !== 'string') {
        throw new Error('send command needs text');
    }

    await client.sendMessage(cmd.to, cmd.text, buildSendOptions(cmd));
    const unreadError = await tryMarkChatUnread(client, cmd.to);
    return { unreadError };
}

module.exports = {
    buildSendOptions,
    sendMessage,
    tryMarkChatUnread,
};
