/* jshint node: true */
'use strict';

var test = require('node:test');
var assert = require('assert');
var actions = require('../src/integrations/message_actions');

test('send options disable sendSeen so the chat is not marked read', function () {
    assert.deepStrictEqual(actions.buildSendOptions({}), { sendSeen: false });
});

test('send options quote the original message from any supported field', function () {
    assert.deepStrictEqual(
        actions.buildSendOptions({ replyTo: 'reply-id', messageId: 'ignored-id' }),
        { sendSeen: false, quotedMessageId: 'reply-id' }
    );
    assert.deepStrictEqual(
        actions.buildSendOptions({ messageId: 'message-id' }),
        { sendSeen: false, quotedMessageId: 'message-id' }
    );
    assert.deepStrictEqual(
        actions.buildSendOptions({ quotedMessageId: 'quoted-id' }),
        { sendSeen: false, quotedMessageId: 'quoted-id' }
    );
});

test('sending a message marks its chat unread afterwards', async function () {
    var calls = [];
    var client = {
        sendMessage: async function (to, text, options) {
            calls.push(['sendMessage', to, text, options]);
        },
        markChatUnread: async function (chatId) {
            calls.push(['markChatUnread', chatId]);
        }
    };

    var result = await actions.sendMessage(client, {
        to: '49123@c.us',
        text: 'Transkript',
        replyTo: 'voice-1'
    });

    assert.strictEqual(result.unreadError, null);
    assert.deepStrictEqual(calls, [
        [
            'sendMessage',
            '49123@c.us',
            'Transkript',
            { sendSeen: false, quotedMessageId: 'voice-1' }
        ],
        ['markChatUnread', '49123@c.us']
    ]);
});

test('a failed unread mark does not turn a delivered message into a failure', async function () {
    var unreadFailure = new Error('mark unread failed');
    var sent = false;
    var client = {
        sendMessage: async function () {
            sent = true;
        },
        markChatUnread: async function () {
            throw unreadFailure;
        }
    };

    var result = await actions.sendMessage(client, {
        to: '49123@c.us',
        text: 'Transkript'
    });

    assert.strictEqual(sent, true);
    assert.strictEqual(result.unreadError, unreadFailure);
});

test('tryMarkChatUnread reports a missing unread API instead of throwing', async function () {
    var error = await actions.tryMarkChatUnread({}, '49123@c.us');

    assert.match(error.message, /markChatUnread/);
});

test('tryMarkChatUnread requires a chat id', async function () {
    var calls = [];
    var client = {
        markChatUnread: async function (chatId) {
            calls.push(chatId);
        }
    };

    var error = await actions.tryMarkChatUnread(client, '');

    assert.match(error.message, /chatId/);
    assert.deepStrictEqual(calls, []);
});
