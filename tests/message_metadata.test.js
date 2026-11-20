/* jshint node: true */
'use strict';

var test = require('node:test');
var assert = require('assert');
var messageMetadata = require('../src/integrations/message_metadata');

test('uses sender chat for incoming direct messages', function () {
    assert.deepStrictEqual(
        messageMetadata.resolveMessageContext({
            from: '491111@c.us',
            to: '499999@c.us',
            fromMe: false
        }),
        {
            chatId: '491111@c.us',
            sender: '491111@c.us'
        }
    );
});

test('uses recipient chat for outgoing direct messages', function () {
    assert.deepStrictEqual(
        messageMetadata.resolveMessageContext({
            from: '499999@c.us',
            to: '491111@c.us',
            fromMe: true
        }),
        {
            chatId: '491111@c.us',
            sender: '499999@c.us'
        }
    );
});

test('keeps original group chat for outgoing group messages', function () {
    assert.deepStrictEqual(
        messageMetadata.resolveMessageContext({
            from: '499999@c.us',
            to: '120363025000000000@g.us',
            fromMe: true
        }),
        {
            chatId: '120363025000000000@g.us',
            sender: '499999@c.us'
        }
    );
});

test('prefers author for incoming group messages', function () {
    assert.deepStrictEqual(
        messageMetadata.resolveMessageContext({
            from: '120363025000000000@g.us',
            to: '499999@c.us',
            author: '491111@c.us',
            fromMe: false
        }),
        {
            chatId: '120363025000000000@g.us',
            sender: '491111@c.us'
        }
    );
});