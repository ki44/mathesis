import { useCallback, useEffect, useRef } from 'react'
import { useChatStore } from '../store/chatStore'
import { useCourseStore } from '../store/courseStore'

export function useChat() {
  const activeConversationId = useChatStore((s) => s.activeConversationId)
  const newConversation = useChatStore((s) => s.newConversation)
  const addMessage = useChatStore((s) => s.addMessage)
  const appendDelta = useChatStore((s) => s.appendDelta)
  const setIsStreaming = useChatStore((s) => s.setIsStreaming)
  const startRerun = useChatStore((s) => s.startRerun)
  const finalizeRerun = useChatStore((s) => s.finalizeRerun)
  const clearVariantRuns = useChatStore((s) => s.clearVariantRuns)
  const fetchProposals = useCourseStore((s) => s.fetchProposals)
  const fetchFiles = useCourseStore((s) => s.fetchFiles)
  const fetchFolders = useCourseStore((s) => s.fetchFolders)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => () => { abortRef.current?.abort() }, [])

  const stopStreaming = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
  }, [])

  const stream = useCallback(
    async (text: string, convId: string, rerun: boolean, variantOverride: Array<{ role: string; content: string }> | null = null) => {
      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller

      let asstId: string | null = null
      const ensureAsst = () => {
        if (!asstId) asstId = addMessage(convId, { role: 'assistant', content: '' })
        return asstId
      }
      setIsStreaming(true)

      try {
        const res = await fetch('/api/chat/stream', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: text, conversation_id: convId, rerun, variant_override: variantOverride }),
          signal: controller.signal,
        })

        if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`)

        const reader = res.body.getReader()
        const decoder = new TextDecoder()
        let buffer = ''

        while (true) {
          const { done, value } = await reader.read()
          buffer += (done ? decoder.decode() + '\n\n' : decoder.decode(value, { stream: true })).replace(/\r\n/g, '\n')

          const parts = buffer.split('\n\n')
          buffer = parts.pop() ?? ''

          for (const part of parts) {
            const lines = part.trim().split('\n')
            let event = ''
            let data = ''
            for (const line of lines) {
              if (line.startsWith('event: ')) event = line.slice(7)
              else if (line.startsWith('data: ')) data = line.slice(6)
            }
            if (!event || !data) continue

            let payload: Record<string, string>
            try {
              payload = JSON.parse(data) as Record<string, string>
            } catch {
              continue
            }

            if (event === 'delta') {
              appendDelta(convId, ensureAsst(), payload.text ?? '')
            } else if (event === 'tool_call') {
              addMessage(convId, { role: 'tool_call', content: `${payload.name}` })
              asstId = null
            } else if (event === 'done') {
              await Promise.all([fetchProposals(), fetchFiles(), fetchFolders()])
            } else if (event === 'error') {
              appendDelta(convId, ensureAsst(), `\n\n⚠ Error: ${payload.message}`)
            }
          }
          if (done) break
        }
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          appendDelta(convId, ensureAsst(), `\n\n⚠ Network error: ${String(err)}`)
        }
      } finally {
        if (abortRef.current === controller) abortRef.current = null
        setIsStreaming(false)
      }
    },
    [addMessage, appendDelta, setIsStreaming, fetchProposals, fetchFiles, fetchFolders],
  )

  const sendMessage = useCallback(
    async (text: string) => {
      const convId = activeConversationId ?? newConversation()
      addMessage(convId, { role: 'user', content: text })

      // If the user is viewing an older variant (not the most recent run), capture its
      // assistant messages so the backend can continue from the correct history context.
      const conv = useChatStore.getState().conversations.find((c) => c.id === convId)
      const vr = conv?.variantRuns
      const variantOverride =
        vr && vr.activeIndex < vr.runs.length - 1
          ? vr.runs[vr.activeIndex]
              .filter((m) => m.role === 'assistant')
              .map((m) => ({ role: 'assistant', content: m.content }))
          : null

      clearVariantRuns(convId)
      await stream(text, convId, false, variantOverride)
    },
    [activeConversationId, newConversation, addMessage, clearVariantRuns, stream],
  )

  const rerunLastMessage = useCallback(async () => {
    const convId = activeConversationId
    if (!convId) return
    const lastUserText = startRerun(convId)
    if (!lastUserText) return
    try {
      await stream(lastUserText, convId, true)
    } finally {
      finalizeRerun(convId)
    }
  }, [activeConversationId, startRerun, finalizeRerun, stream])

  return { sendMessage, rerunLastMessage, stopStreaming }
}

