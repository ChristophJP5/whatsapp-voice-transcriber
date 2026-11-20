function resolveMessageContext(msg) {
    const chatId = msg.fromMe ? (msg.to || msg.from) : msg.from;
    const sender = msg.author || msg.from || chatId;

    return { chatId, sender };
}

module.exports = {
    resolveMessageContext,
};