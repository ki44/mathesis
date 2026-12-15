import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { useChatStore } from '../../store/chatStore'
import type { ChatMessage } from '../../types'
import { useChat } from '../useChat'

const CONV_ID = 'test-conv'

function makeChatMessage(role: ChatMessage['role'], content: string, id = crypto.randomUUID()): ChatMessage {
  return { id, role, content }
}

function emptyStream() {
  return new Response(new ReadableStream({ start: (c) => c.close() }), { status: 200 })
}

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(emptyStream()))
  useChatStore.setState({
    conversations: [{ id: CONV_ID, title: 'Test', messages: [], variantRuns: null, messagesLoaded: true }],
    activeConversationId: CONV_ID,
    isStreaming: false,
  })
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('sendMessage – variant_override', () => {
  it('sends null variant_override when there are no variant runs', async () => {
    // variantRuns is null (set in beforeEach)
    const { result } = renderHook(() => useChat())
    await act(async () => { await result.current.sendMessage('hello') })

    const body = JSON.parse((vi.mocked(globalThis.fetch).mock.calls[0][1] as RequestInit).body as string)
    expect(body.variant_override).toBeNull()
  })

  it('sends null variant_override when the latest variant is active', async () => {
    const v1 = [makeChatMessage('assistant', 'Answer 1')]
    const v2 = [makeChatMessage('assistant', 'Answer 2')]
    useChatStore.setState({
      conversations: [{
        id: CONV_ID,
        title: 'Test',
        messages: [makeChatMessage('user', 'Turn 5'), ...v2],
        variantRuns: { runs: [v1, v2], activeIndex: 1 }, // latest variant selected
        messagesLoaded: true,
      }],
      activeConversationId: CONV_ID,
      isStreaming: false,
    })

    const { result } = renderHook(() => useChat())
    await act(async () => { await result.current.sendMessage('new message') })

    const body = JSON.parse((vi.mocked(globalThis.fetch).mock.calls[0][1] as RequestInit).body as string)
    expect(body.variant_override).toBeNull()
  })

  it('sends the selected variant messages (assistant only) when an older variant is active', async () => {
    const v1: ChatMessage[] = [
      makeChatMessage('assistant', 'Answer 1'),
      makeChatMessage('tool_call', 'some_tool'), // should be filtered out
    ]
    const v2 = [makeChatMessage('assistant', 'Answer 2')]
    useChatStore.setState({
      conversations: [{
        id: CONV_ID,
        title: 'Test',
        messages: [makeChatMessage('user', 'Turn 5'), ...v1],
        variantRuns: { runs: [v1, v2], activeIndex: 0 }, // older variant selected
        messagesLoaded: true,
      }],
      activeConversationId: CONV_ID,
      isStreaming: false,
    })

    const { result } = renderHook(() => useChat())
    await act(async () => { await result.current.sendMessage('new message') })

    const body = JSON.parse((vi.mocked(globalThis.fetch).mock.calls[0][1] as RequestInit).body as string)
    // Only the assistant message from v1; tool_call is excluded
    expect(body.variant_override).toEqual([{ role: 'assistant', content: 'Answer 1' }])
  })
})

describe('sendMessage – HTTP errors', () => {
  it('shows an error in the assistant message and stops streaming when the server fails', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('boom', { status: 500 })))

    const { result } = renderHook(() => useChat())
    await act(async () => { await result.current.sendMessage('hello') })

    const messages = useChatStore.getState().conversations[0].messages
    expect(messages[messages.length - 1].content).toContain('HTTP 500')
    expect(useChatStore.getState().isStreaming).toBe(false)
  })
})

describe('sendMessage – SSE streaming', () => {
  it('does not create an empty assistant bubble before an initial tool_call and handles CRLF', async () => {
    const encoder = new TextEncoder()
    const sse =
      'event: tool_call\r\ndata: {"name":"read_course"}\r\n\r\n' +
      'event: delta\r\ndata: {"text":"Done"}\r\n\r\n' +
      'event: done\r\ndata: {}'
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(
        new Response(
          new ReadableStream({
            start(c) {
              c.enqueue(encoder.encode(sse))
              c.close()
            },
          }),
          { status: 200 },
        ),
      )
      .mockImplementation(() => Promise.resolve(new Response('[]', { status: 200 })))
    vi.stubGlobal('fetch', fetchMock)

    const { result } = renderHook(() => useChat())
    await act(async () => { await result.current.sendMessage('update') })

    const rolesAndContents = useChatStore.getState().conversations[0].messages.map((m) => [m.role, m.content])
    expect(rolesAndContents).toEqual([
      ['user', 'update'],
      ['tool_call', 'read_course'],
      ['assistant', 'Done'],
    ])
  })
})

describe('stopStreaming', () => {
  it('aborts the active stream without appending a network error', async () => {
    vi.stubGlobal('fetch', vi.fn().mockImplementation((_url: string, init?: RequestInit) =>
      new Promise((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')))
      }),
    ))

    const { result } = renderHook(() => useChat())
    let sendPromise!: Promise<void>
    act(() => { sendPromise = result.current.sendMessage('hello') })
    act(() => { result.current.stopStreaming() })
    await act(async () => { await sendPromise })

    expect(useChatStore.getState().isStreaming).toBe(false)
    expect(useChatStore.getState().conversations[0].messages).toHaveLength(1)
  })
})
