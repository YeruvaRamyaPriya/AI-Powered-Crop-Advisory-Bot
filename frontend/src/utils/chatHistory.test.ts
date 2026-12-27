import assert from 'node:assert/strict'
import test from 'node:test'
import {
  buildConversationTitle,
  formatConversationDisplayTitle,
  isVoiceConversationTitle,
  mapConversationMessageToItem,
  mergeChatMessageWithoutDuplicate,
  partitionConversationsByChannel,
  type ChatConversationSummaryRecord,
} from './chatHistory.ts'

test('voice and chat conversation title helpers separate channels cleanly', () => {
  const voiceTitle = buildConversationTitle('టొమాటో తెగులు నిర్వహణ   🌱', 'voice')
  assert.equal(isVoiceConversationTitle(voiceTitle), true)
  assert.equal(formatConversationDisplayTitle(voiceTitle, 'voice'), 'టొమాటో తెగులు నిర్వహణ 🌱')

  const chatTitle = buildConversationTitle('How to control tomato early blight?', 'chat')
  assert.equal(isVoiceConversationTitle(chatTitle), false)
  assert.equal(formatConversationDisplayTitle(chatTitle, 'chat'), 'How to control tomato early blight?')

  // Truncation stays within MySQL VARCHAR(255)
  const veryLong = 'टमाटर की फसल '.repeat(50)
  assert.ok(buildConversationTitle(veryLong, 'voice').length <= 255)
  assert.ok(buildConversationTitle(veryLong, 'chat').length <= 255)

  // Empty fallbacks
  assert.equal(formatConversationDisplayTitle('', 'chat'), 'New chat conversation')
  assert.equal(formatConversationDisplayTitle('[Voice]   ', 'voice'), 'Voice conversation')
})

test('partitionConversationsByChannel separates text and voice conversations preserving order', () => {
  const rows: ChatConversationSummaryRecord[] = [
    {
      id: '3',
      user_id: '11',
      title: '[Voice] Cotton pest query',
      language: 'en',
      message_count: 2,
      created_at: '2026-12-27T07:00:00+00:00',
      updated_at: '2026-12-27T07:01:00+00:00',
    },
    {
      id: '2',
      user_id: '11',
      title: 'Tomato blight advice',
      language: 'hi',
      message_count: 4,
      created_at: '2026-12-27T06:00:00+00:00',
      updated_at: '2026-12-27T06:30:00+00:00',
    },
    {
      id: '1',
      user_id: '11',
      title: null,
      language: 'te',
      message_count: 1,
      created_at: '2026-12-27T05:00:00+00:00',
      updated_at: '2026-12-27T05:00:00+00:00',
    },
  ]

  const { chat, voice } = partitionConversationsByChannel(rows)
  assert.deepEqual(
    chat.map((c) => c.id),
    ['2', '1'],
  )
  assert.deepEqual(
    voice.map((c) => c.id),
    ['3'],
  )
})

test('mapConversationMessageToItem and duplicate merging preserve Unicode and metadata', () => {
  const mapped = mapConversationMessageToItem(
    {
      id: '42',
      conversation_id: '7',
      sender: 'assistant',
      message_text: 'టొమాటో ఆకులపై మచ్చలు తొలగించండి.',
      language: null,
      model_name: 'llama-3.3-70b-versatile',
      created_at: '2026-12-27T07:10:00+00:00',
    },
    'te',
  )

  assert.equal(mapped.id, '42')
  assert.equal(mapped.role, 'assistant')
  assert.equal(mapped.language, 'te')
  assert.equal(mapped.model, 'llama-3.3-70b-versatile')

  const withRag = mapConversationMessageToItem(
    {
      id: '43',
      conversation_id: '7',
      sender: 'assistant',
      message_text: 'Grounded answer',
      language: 'en',
      model_name: 'llama-3.3-70b-versatile',
      rag_grounded: true,
      knowledge_base_status: 'grounded',
      sources: [
        {
          document_title: 'NIPHM Tomato IPM',
          source_organization: 'NIPHM',
          page_number: 18,
          source_url: 'https://niphm.gov.in/IPMPackages/Tomato.pdf',
          similarity_score: 0.89,
        },
      ],
      evidence_notice: 'Verified from institutional manual.',
      created_at: '2026-12-27T07:12:00+00:00',
    },
    'en',
  )
  assert.equal(withRag.ragGrounded, true)
  assert.equal(withRag.knowledgeBaseStatus, 'grounded')
  assert.equal(withRag.sources?.length, 1)
  assert.equal(withRag.sources?.[0].page_number, 18)
  assert.equal(withRag.evidenceNotice, 'Verified from institutional manual.')

  const list1 = mergeChatMessageWithoutDuplicate([], mapped)
  assert.equal(list1.length, 1)

  const updated = mergeChatMessageWithoutDuplicate(list1, { ...mapped, ragGrounded: true })
  assert.equal(updated.length, 1)
  assert.equal(updated[0].ragGrounded, true)
  assert.equal(updated[0].content, 'టొమాటో ఆకులపై మచ్చలు తొలగించండి.')
})
