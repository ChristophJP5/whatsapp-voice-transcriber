/* jshint node: true */
'use strict';

var test = require('node:test');
var assert = require('assert');
var fs = require('fs');
var os = require('os');
var path = require('path');
var bridgeHandlers = require('../src/integrations/bridge_handlers');

function collectEvents() {
    var events = [];
    return {
        events: events,
        emit: function (event, data) {
            events.push({ event: event, data: data });
        }
    };
}

function buildVoiceMessage(overrides) {
    var msg = {
        id: { id: 'voice-1', _serialized: 'true_49111@c.us_voice-1' },
        from: '49111@c.us',
        to: '49999@c.us',
        fromMe: false,
        type: 'ptt',
        timestamp: 123,
        hasMedia: true,
        downloadMedia: async function () {
            return {
                mimetype: 'audio/ogg',
                data: Buffer.from('hello').toString('base64')
            };
        }
    };
    Object.keys(overrides || {}).forEach(function (key) {
        msg[key] = overrides[key];
    });
    return msg;
}

function buildClient(info) {
    var calls = [];
    var client = {
        calls: calls,
        info: info,
        sendMessage: async function (to, text, options) {
            calls.push(['sendMessage', to, text, options]);
        },
        markChatUnread: async function (chatId) {
            calls.push(['markChatUnread', chatId]);
        }
    };
    return client;
}

test('formatError prefers the error message', function () {
    assert.strictEqual(bridgeHandlers.formatError(new Error('boom')), 'boom');
    assert.strictEqual(bridgeHandlers.formatError({ message: 'object message' }), 'object message');
});

test('formatError falls back to strings and JSON', function () {
    assert.strictEqual(bridgeHandlers.formatError('plain text'), 'plain text');
    assert.strictEqual(bridgeHandlers.formatError({ statusCode: 500 }), '{"statusCode":500}');
});

test('formatError stringifies non-serializable values', function () {
    var circular = {};
    circular.self = circular;

    assert.strictEqual(bridgeHandlers.formatError(circular), '[object Object]');
});

test('message_create ignores non-voice messages after logging them', async function () {
    var collector = collectEvents();
    var client = buildClient({});
    var handler = bridgeHandlers.createMessageCreateHandler({
        client: client,
        emit: collector.emit,
        tempDir: os.tmpdir()
    });

    await handler(buildVoiceMessage({ type: 'chat' }));

    assert.deepStrictEqual(collector.events.map(function (entry) { return entry.event; }), ['status']);
    assert.strictEqual(collector.events[0].data.phase, 'message_create_debug');
});

test('voice message is downloaded into the temp directory and reported', async function () {
    var collector = collectEvents();
    var client = buildClient({});
    var tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'wa-bridge-'));
    var handler = bridgeHandlers.createMessageCreateHandler({
        client: client,
        emit: collector.emit,
        tempDir: tempDir
    });

    await handler(buildVoiceMessage());

    var downloaded = collector.events.find(function (entry) { return entry.event === 'audio_downloaded'; });
    assert.ok(downloaded);
    assert.strictEqual(downloaded.data.messageId, 'true_49111@c.us_voice-1');
    assert.strictEqual(downloaded.data.chatId, '49111@c.us');
    assert.strictEqual(downloaded.data.sender, '49111@c.us');
    assert.ok(downloaded.data.filepath.indexOf(tempDir) === 0);
    assert.strictEqual(fs.readFileSync(downloaded.data.filepath, 'utf8'), 'hello');
    assert.deepStrictEqual(client.calls, [['markChatUnread', '49111@c.us']]);
});

test('voice message without media reports an error', async function () {
    var collector = collectEvents();
    var client = buildClient({});
    var handler = bridgeHandlers.createMessageCreateHandler({
        client: client,
        emit: collector.emit,
        tempDir: os.tmpdir()
    });

    await handler(buildVoiceMessage({ hasMedia: false }));

    var errorEvent = collector.events.find(function (entry) { return entry.event === 'error'; });
    assert.strictEqual(errorEvent.data.error, 'Message has no media');
});

test('voice message with failed download reports an error', async function () {
    var collector = collectEvents();
    var client = buildClient({});
    var handler = bridgeHandlers.createMessageCreateHandler({
        client: client,
        emit: collector.emit,
        tempDir: os.tmpdir()
    });

    await handler(buildVoiceMessage({
        downloadMedia: async function () {
            return null;
        }
    }));

    var errorEvent = collector.events.find(function (entry) { return entry.event === 'error'; });
    assert.strictEqual(errorEvent.data.error, 'Media download failed');
});

test('a failed unread mark is reported after the download', async function () {
    var collector = collectEvents();
    var client = buildClient({});
    client.markChatUnread = async function () {
        throw new Error('mark unread failed');
    };
    var handler = bridgeHandlers.createMessageCreateHandler({
        client: client,
        emit: collector.emit,
        tempDir: os.tmpdir()
    });

    await handler(buildVoiceMessage());

    var unreadFailure = collector.events.find(function (entry) {
        return entry.event === 'status' && entry.data.phase === 'mark_unread_failed';
    });
    assert.ok(unreadFailure);
    assert.strictEqual(unreadFailure.data.error, 'mark unread failed');
});

test('send command forwards the message and emits sent', async function () {
    var collector = collectEvents();
    var client = buildClient({});
    var handler = bridgeHandlers.createCommandHandler({
        client: client,
        emit: collector.emit,
        shutdown: async function () {}
    });

    await handler(JSON.stringify({ action: 'send', to: '49123@c.us', text: 'Hallo', replyTo: 'voice-1' }));

    assert.deepStrictEqual(collectedEvents(collector, 'sent'), [
        { event: 'sent', data: { to: '49123@c.us', success: true } }
    ]);
    assert.deepStrictEqual(client.calls, [
        ['sendMessage', '49123@c.us', 'Hallo', { sendSeen: false, quotedMessageId: 'voice-1' }],
        ['markChatUnread', '49123@c.us']
    ]);
});

test('send command failure is reported to the daemon', async function () {
    var collector = collectEvents();
    var client = buildClient({});
    var handler = bridgeHandlers.createCommandHandler({
        client: client,
        emit: collector.emit,
        shutdown: async function () {}
    });

    await handler(JSON.stringify({ action: 'send', to: '49123@c.us' }));

    assert.deepStrictEqual(collectedEvents(collector, 'sent'), [
        { event: 'sent', data: { to: '49123@c.us', success: false, error: 'send command needs text' } }
    ]);
});

test('status command reports client readiness', async function () {
    var collector = collectEvents();
    var client = buildClient({ wid: { _serialized: '49999@c.us' } });
    var handler = bridgeHandlers.createCommandHandler({
        client: client,
        emit: collector.emit,
        shutdown: async function () {}
    });

    await handler(JSON.stringify({ action: 'status' }));
    await handler(JSON.stringify({ action: 'unknown' }));

    assert.deepStrictEqual(collectedEvents(collector, 'status'), [
        { event: 'status', data: { ready: true, info: { wid: '49999@c.us' } } }
    ]);
});

test('status command reports missing client info', async function () {
    var collector = collectEvents();
    var client = buildClient(undefined);
    var handler = bridgeHandlers.createCommandHandler({
        client: client,
        emit: collector.emit,
        shutdown: async function () {}
    });

    await handler(JSON.stringify({ action: 'status' }));

    assert.deepStrictEqual(collectedEvents(collector, 'status'), [
        { event: 'status', data: { ready: false, info: null } }
    ]);
});

test('quit command emits shutdown and awaits the shutdown hook', async function () {
    var collector = collectEvents();
    var shutdownCalls = 0;
    var client = buildClient({});
    var handler = bridgeHandlers.createCommandHandler({
        client: client,
        emit: collector.emit,
        shutdown: async function () {
            shutdownCalls += 1;
        }
    });

    await handler(JSON.stringify({ action: 'quit' }));

    assert.deepStrictEqual(collectedEvents(collector, 'shutdown'), [
        { event: 'shutdown', data: {} }
    ]);
    assert.strictEqual(shutdownCalls, 1);
});

test('invalid command line is reported as an error', async function () {
    var collector = collectEvents();
    var client = buildClient({});
    var handler = bridgeHandlers.createCommandHandler({
        client: client,
        emit: collector.emit,
        shutdown: async function () {}
    });

    await handler('{not json');

    assert.strictEqual(collector.events.length, 1);
    assert.strictEqual(collector.events[0].event, 'error');
    assert.match(collector.events[0].data.error, /^Invalid command: /);
});

function collectedEvents(collector, eventName) {
    return collector.events.filter(function (entry) { return entry.event === eventName; });
}
