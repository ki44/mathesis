import { useState, useRef, useEffect, useCallback, useMemo } from 'react'
import Editor, { DiffEditor, type OnMount } from '@monaco-editor/react'
import { MarkdownRenderer, calloutTheme, CALLOUT_RE, calloutMod } from './MarkdownRenderer'
import { useThemeStore } from '../store/themeStore'
import type * as Monaco from 'monaco-editor'
import { useCourseStore } from '../store/courseStore'
import type { HunkDecision } from '../types'

type ILineChange = Monaco.editor.ILineChange
type IDiffEditor = Monaco.editor.IDiffEditor

// ─── Shared helpers ───────────────────────────────────────────────────────────

const BTN_BASE_STYLE: React.CSSProperties = {
  border: 'none',
  borderRadius: 5,
  color: '#fff',
  padding: '4px 10px',
  cursor: 'pointer',
  fontSize: 12,
  fontWeight: 600,
  whiteSpace: 'nowrap',
  transition: 'opacity 0.1s',
}

const WIDGET_BTN_BASE = 'border-radius:4px;padding:2px 10px;font-size:11px;font-weight:600;cursor:pointer;font-family:inherit;'
const ACCEPT_ACTIVE = '#16a34a', ACCEPT_BG = 'rgba(22,163,74,0.1)', ACCEPT_BORDER = 'rgba(22,163,74,0.5)', ACCEPT_TEXT = '#4ade80'
const REJECT_ACTIVE = '#dc2626', REJECT_BG = 'rgba(220,38,38,0.1)', REJECT_BORDER = 'rgba(220,38,38,0.5)', REJECT_TEXT = '#f87171'

// ─── Pure utility ─────────────────────────────────────────────────────────────

type InnerSegment = { text: string; hunkIndex: number | null }
type FlatSegment = { kind: 'flat'; text: string; hunkIndex: number | null }
type CalloutSegment = { kind: 'callout'; title: string; calloutType: string; permanent: boolean; defaultOpen: boolean; inner: InnerSegment[] }
type ContentSegment = FlatSegment | CalloutSegment

/** Split content into annotated segments. Callout blocks (> [!TYPE]) become CalloutSegment with
 *  per-body-paragraph hunk assignment; all other content becomes FlatSegment. */
function buildAnnotatedContent(content: string, hunks: ILineChange[], side: 'original' | 'modified'): ContentSegment[] {
  const lines = content.split('\n')
  const lineHunk = new Map<number, number>()
  hunks.forEach((hunk, idx) => {
    const start = side === 'original' ? hunk.originalStartLineNumber : hunk.modifiedStartLineNumber
    const end   = side === 'original' ? hunk.originalEndLineNumber   : hunk.modifiedEndLineNumber
    if (end > 0) for (let l = start; l <= end; l++) lineHunk.set(l, idx)
  })

  const result: ContentSegment[] = []
  let i = 0
  while (i < lines.length) {
    if (lines[i].startsWith('>')) {
      let j = i
      while (j < lines.length && lines[j].startsWith('>')) j++
      const blockLines = lines.slice(i, j)
      const firstContent = blockLines[0].replace(/^>\s?/, '')
      const calloutM = firstContent.match(CALLOUT_RE)
      if (calloutM) {
        const [, type, mod, rawTitle] = calloutM
        const { permanent, defaultOpen } = calloutMod(mod)
        const inner: InnerSegment[] = []
        let k = 1
        while (k < blockLines.length) {
          const hunkIdx = lineHunk.get(i + k + 1) ?? null
          let m = k
          while (m < blockLines.length && (lineHunk.get(i + m + 1) ?? null) === hunkIdx) m++
          inner.push({ text: blockLines.slice(k, m).map(l => l.replace(/^>\s?/, '')).join('\n'), hunkIndex: hunkIdx })
          k = m
        }
        result.push({ kind: 'callout', title: rawTitle || type, calloutType: type.toLowerCase(), permanent, defaultOpen, inner })
      } else {
        let blockHunk: number | null = null
        for (let l = i; l < j; l++) { const h = lineHunk.get(l + 1); if (h !== undefined) { blockHunk = h; break } }
        result.push({ kind: 'flat', text: blockLines.join('\n'), hunkIndex: blockHunk })
      }
      i = j
    } else {
      const hunkIdx = lineHunk.get(i + 1) ?? null
      let j = i
      while (j < lines.length && !lines[j].startsWith('>') && (lineHunk.get(j + 1) ?? null) === hunkIdx) j++
      result.push({ kind: 'flat', text: lines.slice(i, j).join('\n'), hunkIndex: hunkIdx })
      i = j
    }
  }
  return result
}

function hunkDecisionStyle(type: 'accept' | 'reject', accepted: boolean | null): React.CSSProperties {
  if (type === 'accept') {
    return { ...BTN_BASE_STYLE, background: accepted === true ? ACCEPT_ACTIVE : ACCEPT_BG, border: `1px solid ${accepted === true ? ACCEPT_ACTIVE : ACCEPT_BORDER}`, color: accepted === true ? '#fff' : ACCEPT_TEXT, padding: '2px 10px', fontSize: 11 }
  }
  return { ...BTN_BASE_STYLE, background: accepted === false ? REJECT_ACTIVE : REJECT_BG, border: `1px solid ${accepted === false ? REJECT_ACTIVE : REJECT_BORDER}`, color: accepted === false ? '#fff' : REJECT_TEXT, padding: '2px 10px', fontSize: 11 }
}

function InlineCalloutContainer({ title, calloutType, permanent, inner, side, open, onToggle, hunks, decisions, setDecisions }: {
  title: string
  calloutType?: string
  permanent: boolean
  inner: InnerSegment[]
  side: 'original' | 'modified'
  open: boolean
  onToggle: () => void
  hunks: ILineChange[]
  decisions: HunkDecision[]
  setDecisions: React.Dispatch<React.SetStateAction<HunkDecision[]>>
}) {
  const theme = calloutTheme(calloutType)
  const isOpen = permanent || open
  const decide = (idx: number, v: boolean) =>
    setDecisions(prev => prev.map((d, k) => k === idx ? { ...d, accepted: v } : d))
  return (
    <div style={{ border: `1px solid ${theme.border}`, borderRadius: 6, margin: '1em 0', overflow: 'hidden', background: theme.bg }}>
      <div onClick={permanent ? undefined : onToggle} style={{ padding: '8px 14px', background: 'var(--bg-2)', color: theme.title, fontWeight: 600, cursor: permanent ? 'default' : 'pointer', display: 'flex', alignItems: 'center', gap: 8, userSelect: 'none' }}>
        {!permanent && <span style={{ fontSize: 11, display: 'inline-block', transform: isOpen ? 'rotate(90deg)' : 'none', transition: 'transform 0.15s' }}>▶</span>}
        {title}
      </div>
      {isOpen && (
        <div style={{ padding: '4px 16px 8px', borderTop: '1px solid var(--border)' }}>
          {inner.map((seg, idx) => {
            if (seg.hunkIndex === null) return <div key={idx}><MarkdownRenderer content={seg.text} compact /></div>
            const hunkIdx = seg.hunkIndex
            const dec = decisions[hunkIdx]
            if (side === 'original') {
              const isPureDeletion = hunks[hunkIdx]?.modifiedEndLineNumber === 0
              return (
                <div key={idx} style={{ position: 'relative', background: 'rgba(220,38,38,0.10)', borderLeft: '3px solid rgba(200,60,60,0.55)', paddingLeft: 8, marginLeft: -8, paddingRight: isPureDeletion ? 140 : 0 }}>
                  {isPureDeletion && (
                    <div style={{ position: 'absolute', top: 4, right: 4, display: 'flex', gap: 4 }}>
                      <button onClick={() => decide(hunkIdx, true)} style={hunkDecisionStyle('accept', dec?.accepted ?? null)}>Accept</button>
                      <button onClick={() => decide(hunkIdx, false)} style={hunkDecisionStyle('reject', dec?.accepted ?? null)}>Reject</button>
                    </div>
                  )}
                  <MarkdownRenderer content={seg.text} compact />
                </div>
              )
            }
            return (
              <div key={idx} style={{ position: 'relative', background: 'rgba(34,197,94,0.10)', borderLeft: '3px solid rgba(34,197,94,0.55)', paddingLeft: 8, marginLeft: -8, paddingRight: 140 }}>
                <div style={{ position: 'absolute', top: 4, right: 4, display: 'flex', gap: 4 }}>
                  <button onClick={() => decide(hunkIdx, true)} style={hunkDecisionStyle('accept', dec?.accepted ?? null)}>Accept</button>
                  <button onClick={() => decide(hunkIdx, false)} style={hunkDecisionStyle('reject', dec?.accepted ?? null)}>Reject</button>
                </div>
                <MarkdownRenderer content={seg.text} compact />
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

export function computeMergedContent(
  decs: HunkDecision[],
  hunks: ILineChange[],
  originalContent: string,
  modifiedContent: string,
): string {
  const originalLines = originalContent === '' ? [] : originalContent.split('\n')
  const modifiedLines = modifiedContent === '' ? [] : modifiedContent.split('\n')

  const acceptedHunks = hunks
    .filter((_, i) => decs[i]?.accepted === true)
    .sort((a, b) => b.originalStartLineNumber - a.originalStartLineNumber)

  const result = [...originalLines]
  for (const hunk of acceptedHunks) {
    const origStart = hunk.originalStartLineNumber - 1
    const origEnd = hunk.originalEndLineNumber
    const modStart = hunk.modifiedStartLineNumber - 1
    const modEnd = hunk.modifiedEndLineNumber
    const replacement = modEnd === 0 ? [] : modifiedLines.slice(modStart, modEnd)
    if (origEnd === 0) {
      result.splice(Math.min(origStart + 1, result.length), 0, ...replacement)
    } else {
      result.splice(origStart, origEnd - origStart, ...replacement)
    }
  }
  return result.join('\n')
}

// ─── Live preview pane ────────────────────────────────────────────────────────

/** Walk up the DOM from `node` to find the nearest ancestor with data-source-line, stopping at `root`. */
function findSourceLine(node: Node | null, root: Node, attr: 'data-source-line' | 'data-source-line-end' = 'data-source-line'): number | null {
  let cur: Node | null = node instanceof Text ? node.parentElement : node
  while (cur && cur !== root) {
    if (cur instanceof Element) {
      const v = cur.getAttribute(attr)
      if (v !== null && v !== '') return Number(v)
    }
    cur = cur.parentElement
  }
  return null
}

function LiveMarkdownPreview({
  content,
  cursorLine,
  scrollRef,
  showBorder,
}: {
  content: string
  cursorLine: number
  scrollRef: React.RefObject<HTMLDivElement | null>
  showBorder: boolean
}) {
  const contentRef = useRef<HTMLDivElement>(null)
  const activeBestRef = useRef<HTMLElement | null>(null)

  useEffect(() => {
    const root = contentRef.current
    if (!root) return
    const raf = requestAnimationFrame(() => {
      if (activeBestRef.current) {
        activeBestRef.current.style.outline = ''
        activeBestRef.current = null
      }
      const elements = Array.from(root.querySelectorAll<HTMLElement>('[data-source-line]'))
      const best = elements.reduce<HTMLElement | null>((acc, el) =>
        parseInt(el.getAttribute('data-source-line') ?? '0') <= cursorLine ? el : acc, null)
      if (!best) return
      best.style.outline = '2px solid rgba(127, 109, 242, 0.35)'
      activeBestRef.current = best
    })
    return () => cancelAnimationFrame(raf)
  }, [cursorLine, content])

  function handleKeyDown(e: React.KeyboardEvent) {
    if ((e.ctrlKey || e.metaKey) && e.key === 'a') {
      e.preventDefault()
      const root = contentRef.current
      if (!root) return
      const range = document.createRange()
      range.selectNodeContents(root)
      const sel = window.getSelection()
      sel?.removeAllRanges()
      sel?.addRange(range)
    }
  }

  function handleCopy(e: React.ClipboardEvent) {
    const sel = window.getSelection()
    const root = contentRef.current
    if (!sel || sel.isCollapsed || !root) return
    const range = sel.getRangeAt(0)
    // Bail if selection is entirely outside our preview
    if (!root.contains(range.commonAncestorContainer)) return

    const lines = content.split('\n')
    const startLine = findSourceLine(range.startContainer, root, 'data-source-line')
    const endLine =
      findSourceLine(range.endContainer, root, 'data-source-line-end') ??
      findSourceLine(range.endContainer, root, 'data-source-line')

    // Fall back to full content if we can't resolve lines
    const from = startLine !== null ? startLine - 1 : 0
    const to = endLine !== null ? endLine : lines.length

    const markdownText = lines.slice(from, to).join('\n')
    e.preventDefault()
    e.clipboardData.setData('text/plain', markdownText)
  }

  return (
    <div
      ref={scrollRef as React.RefObject<HTMLDivElement>}
      tabIndex={0}
      onKeyDown={handleKeyDown}
      onCopy={handleCopy}
      style={{ flex: 1, overflowY: 'auto', borderLeft: showBorder ? '1px solid var(--border)' : 'none', minWidth: 0, outline: 'none' }}
    >
      <div ref={contentRef}>
        <MarkdownRenderer content={content} />
      </div>
    </div>
  )
}

// ─── Plain editor (no proposal) ──────────────────────────────────────────────

function PlainEditor() {
  const files = useCourseStore((s) => s.files)
  const activeFilename = useCourseStore((s) => s.activeFilename)
  const saveFile = useCourseStore((s) => s.saveFile)
  const fileRevisions = useCourseStore((s) => s.fileRevisions)
  const { theme } = useThemeStore()

  const activeFile = files.find((f) => f.filename === activeFilename)
  const revision = fileRevisions[activeFilename ?? ''] ?? 0

  const [isDirty, setIsDirty] = useState(false)
  const [saveError, setSaveError] = useState<string | null>(null)
  const [liveContent, setLiveContent] = useState(activeFile?.content ?? '')
  const [cursorLine, setCursorLine] = useState(1)
  const [showEdit, setShowEdit] = useState(true)
  const currentValueRef = useRef<string>('')
  const savedContentRef = useRef<string>('')
  const debounceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const previewScrollRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    clearTimeout(debounceTimerRef.current ?? undefined)
    setIsDirty(false)
    setSaveError(null)
    const content = activeFile?.content ?? ''
    currentValueRef.current = content
    savedContentRef.current = content
    setLiveContent(content)
    return () => {
      clearTimeout(debounceTimerRef.current ?? undefined)
      if (activeFilename && currentValueRef.current !== savedContentRef.current) {
        void saveFile(activeFilename, currentValueRef.current).catch(() => {})
      }
    }
  }, [activeFilename, revision]) // eslint-disable-line react-hooks/exhaustive-deps

  const saveRef = useRef<() => Promise<void>>(async () => {})
  saveRef.current = async () => {
    if (!activeFilename || !isDirty) return
    try {
      await saveFile(activeFilename, currentValueRef.current)
      savedContentRef.current = currentValueRef.current
      setIsDirty(false)
      setSaveError(null)
    } catch {
      setSaveError('Save failed')
    }
  }

  const handleMount: OnMount = (editor, monacoInstance) => {
    editor.addCommand(
      monacoInstance.KeyMod.CtrlCmd | monacoInstance.KeyCode.KeyS,
      () => { void saveRef.current() },
    )
    editor.onDidBlurEditorText(() => {
      clearTimeout(debounceTimerRef.current ?? undefined)
      void saveRef.current()
    })
    editor.onDidChangeCursorPosition((e) => {
      setCursorLine(e.position.lineNumber)
    })
    editor.onDidScrollChange(() => {
      const pane = previewScrollRef.current
      if (!pane) return
      const scrollRatio = editor.getScrollTop() / Math.max(1, editor.getScrollHeight() - editor.getLayoutInfo().height)
      pane.scrollTop = scrollRatio * Math.max(0, pane.scrollHeight - pane.clientHeight)
    })
    editor.onKeyDown((e) => {
      const sel = editor.getSelection()
      const model = editor.getModel()
      if (!sel || !model) return

      // '>' typed over a multi-line selection → prefix each selected line with '> '
      if (e.browserEvent.key === '>' && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (sel.startLineNumber < sel.endLineNumber) {
          e.preventDefault()
          e.stopPropagation()
          const ops = []
          for (let line = sel.startLineNumber; line <= sel.endLineNumber; line++)
            ops.push({ range: new monacoInstance.Range(line, 1, line, 1), text: '> ' })
          editor.executeEdits('blockquote-add', ops)
        }
        return
      }

      // Ctrl+< → remove '> '/'>' prefix from selected lines
      if (e.browserEvent.key === '<' && (e.ctrlKey || e.metaKey) && !e.altKey) {
        e.preventDefault()
        e.stopPropagation()
        const ops = []
        for (let line = sel.startLineNumber; line <= sel.endLineNumber; line++) {
          const m = model.getLineContent(line).match(/^(>\s?)/)
          if (m) ops.push({ range: new monacoInstance.Range(line, 1, line, m[1].length + 1), text: '' })
        }
        if (ops.length) editor.executeEdits('blockquote-remove', ops)
        return
      }

      // Enter → continue '>' prefix when current line starts with '> '
      if (e.browserEvent.key === 'Enter' && !e.ctrlKey && !e.metaKey && !e.altKey && !e.shiftKey) {
        if (sel.startLineNumber === sel.endLineNumber) {
          if (/^>\s/.test(model.getLineContent(sel.startLineNumber))) {
            e.preventDefault()
            e.stopPropagation()
            editor.trigger('keyboard', 'type', { text: '\n> ' })
          }
        }
      }
    })
  }

  if (!activeFile) return null

  return (
    <div style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
      <div
        style={{
          padding: '4px 16px',
          borderBottom: '1px solid var(--border)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'flex-end',
          gap: 8,
          background: 'var(--bg-2)',
        }}
      >
        {saveError && <span style={{ color: '#f87171', fontSize: 12 }}>{saveError}</span>}
        {isDirty && (
          <span title="Unsaved changes (Ctrl+S)" style={{ color: '#f9c74f', fontSize: 12 }}>●</span>
        )}
        <button
          onClick={() => setShowEdit((v) => !v)}
          style={{ background: 'none', border: '1px solid var(--border-2)', borderRadius: 4, color: 'var(--text-2)', padding: '2px 10px', fontSize: 12, cursor: 'pointer' }}
        >
          {showEdit ? 'Hide edit' : 'Show edit'}
        </button>
      </div>
      <div style={{ flex: 1, display: 'flex', overflow: 'hidden' }}>
        <div style={{ flex: 1, minWidth: 0, display: showEdit ? 'flex' : 'none' }}>
            <Editor
              key={`${activeFilename}-${revision}`}
              width="100%"
              height="100%"
              language="markdown"
              theme={theme === 'dark' ? 'vs-dark' : 'vs'}
              defaultValue={activeFile.content}
              onMount={handleMount}
              onChange={(value) => {
                if (value !== undefined) {
                  currentValueRef.current = value
                  setLiveContent(value)
                  setIsDirty(value !== savedContentRef.current)
                  clearTimeout(debounceTimerRef.current ?? undefined)
                  debounceTimerRef.current = setTimeout(() => void saveRef.current(), 2000)
                }
              }}
              options={{
                minimap: { enabled: false },
                wordWrap: 'on',
                fontSize: 14,
                scrollBeyondLastLine: false,
                lineNumbers: 'off',
                padding: { top: 24 },
              }}
            />
          </div>
        <LiveMarkdownPreview
          content={liveContent}
          cursorLine={cursorLine}
          scrollRef={previewScrollRef}
          showBorder={showEdit}
        />
      </div>
    </div>
  )
}

// ─── Diff editor (proposal present) ──────────────────────────────────────────

function DiffReview({ isPreview, setIsPreview }: { isPreview: boolean; setIsPreview: React.Dispatch<React.SetStateAction<boolean>> }) {
  const files = useCourseStore((s) => s.files)
  const activeFilename = useCourseStore((s) => s.activeFilename)
  const proposals = useCourseStore((s) => s.proposals)
  const applyChanges = useCourseStore((s) => s.applyChanges)
  const rejectProposal = useCourseStore((s) => s.rejectProposal)

  const editorRef = useRef<IDiffEditor | null>(null)
  const initializedRef = useRef(false)
  const disposedRef = useRef(false)
  const retryTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const disposablesRef = useRef<Monaco.IDisposable[]>([])
  const zoneIdsRef = useRef<string[]>([])
  const btnRefsRef = useRef<Array<{ accept: HTMLButtonElement; reject: HTMLButtonElement }>>([])
  const leftScrollRef = useRef<HTMLDivElement | null>(null)
  const rightScrollRef = useRef<HTMLDivElement | null>(null)
  const syncingScroll = useRef(false)
  const [hunks, setHunks] = useState<ILineChange[]>([])
  const [decisions, setDecisions] = useState<HunkDecision[]>([])
  const [openCallouts, setOpenCallouts] = useState<Record<number, boolean>>({})
  const [isApplying, setIsApplying] = useState(false)
  const [modifiedContent, setModifiedContent] = useState('')
  const { theme } = useThemeStore()

  const activeFile = files.find((f) => f.filename === activeFilename)
  const originalContent = activeFile?.content ?? ''
  const proposal = activeFilename ? proposals[activeFilename] : undefined

  useEffect(() => {
    disposedRef.current = false
    return () => {
      disposedRef.current = true
      if (retryTimerRef.current) clearTimeout(retryTimerRef.current)
      disposablesRef.current.forEach((d) => d.dispose())
      disposablesRef.current = []
    }
  }, [])

  // Reset hunk state and live content when proposal changes
  useEffect(() => {
    initializedRef.current = false
    setHunks([])
    setDecisions([])
    setOpenCallouts({})
    setModifiedContent(proposal?.proposed_content ?? '')
  }, [activeFilename, proposal?.proposed_content]) // eslint-disable-line react-hooks/exhaustive-deps

  function decide(idx: number, v: boolean) {
    setDecisions(prev => prev.map((d, i) => i === idx ? { ...d, accepted: v } : d))
  }

  const handleMount = useCallback((editor: IDiffEditor) => {
    editorRef.current = editor
    disposablesRef.current.forEach((d) => d.dispose())
    disposablesRef.current = []

    // syncHunks is called on every diff update. It keeps hunks in sync with Monaco's live
    // diff output. decisions is only reset on the first successful init (per proposal).
    const syncHunks = () => {
      if (disposedRef.current) return
      const changes = editor.getLineChanges()
      if (changes === null) {
        // Monaco hasn't computed the diff yet — retry
        retryTimerRef.current = setTimeout(syncHunks, 100)
        return
      }
      if (!initializedRef.current) {
        if (changes.length === 0) {
          // Diff is empty — nothing to initialize yet, wait for onDidUpdateDiff to retry
          return
        }
        initializedRef.current = true
        setDecisions(changes.map(() => ({ accepted: null })))
      } else {
        setDecisions((prev) =>
          prev.length === changes.length ? prev : changes.map((_, i) => prev[i] ?? { accepted: null }),
        )
      }
      setHunks(changes)
    }

    disposablesRef.current.push(editor.onDidUpdateDiff(syncHunks))
    retryTimerRef.current = setTimeout(syncHunks, 300)

    // Keep modifiedContent in sync with manual edits in the diff editor
    const modEditor = editor.getModifiedEditor()
    disposablesRef.current.push(modEditor.onDidChangeModelContent(() => setModifiedContent(modEditor.getValue())))
  }, [])

  // Create per-hunk accept/reject widgets when hunks are initialised
  useEffect(() => {
    if (!editorRef.current || hunks.length === 0) return
    const modEditor = editorRef.current.getModifiedEditor()

    btnRefsRef.current = []
    modEditor.changeViewZones((accessor) => {
      zoneIdsRef.current.forEach((id) => accessor.removeZone(id))
      zoneIdsRef.current = []

      hunks.forEach((hunk, i) => {
        const lineNumber =
          hunk.modifiedEndLineNumber > 0
            ? hunk.modifiedEndLineNumber
            : hunk.modifiedStartLineNumber > 0
              ? hunk.modifiedStartLineNumber
              : 1

        const container = document.createElement('div')
        container.style.cssText =
          'position:relative;z-index:100;display:flex;flex-direction:row;gap:6px;padding:2px 8px;justify-content:flex-end;pointer-events:all;'

        const acceptBtn = document.createElement('button')
        acceptBtn.textContent = 'Accept'
        acceptBtn.style.cssText = `${WIDGET_BTN_BASE}background:${ACCEPT_BG};border:1px solid ${ACCEPT_BORDER};color:${ACCEPT_TEXT};`
        acceptBtn.onclick = () => decide(i, true)

        const rejectBtn = document.createElement('button')
        rejectBtn.textContent = 'Reject'
        rejectBtn.style.cssText = `${WIDGET_BTN_BASE}background:${REJECT_BG};border:1px solid ${REJECT_BORDER};color:${REJECT_TEXT};`
        rejectBtn.onclick = () => decide(i, false)

        container.appendChild(acceptBtn)
        container.appendChild(rejectBtn)
        btnRefsRef.current.push({ accept: acceptBtn, reject: rejectBtn })

        zoneIdsRef.current.push(accessor.addZone({ afterLineNumber: lineNumber, heightInPx: 26, domNode: container }))
      })
    })

    return () => {
      if (editorRef.current) {
        const mod = editorRef.current.getModifiedEditor()
        mod.changeViewZones((accessor) => {
          zoneIdsRef.current.forEach((id) => accessor.removeZone(id))
        })
        zoneIdsRef.current = []
        btnRefsRef.current = []
      }
    }
  }, [hunks])

  // Sync button visual states without rebuilding widgets
  useEffect(() => {
    decisions.forEach((dec, i) => {
      const btns = btnRefsRef.current[i]
      if (!btns) return
      btns.accept.style.background = dec.accepted === true ? ACCEPT_ACTIVE : ACCEPT_BG
      btns.accept.style.borderColor = dec.accepted === true ? ACCEPT_ACTIVE : ACCEPT_BORDER
      btns.accept.style.color = dec.accepted === true ? '#fff' : ACCEPT_TEXT
      btns.reject.style.background = dec.accepted === false ? REJECT_ACTIVE : REJECT_BG
      btns.reject.style.borderColor = dec.accepted === false ? REJECT_ACTIVE : REJECT_BORDER
      btns.reject.style.color = dec.accepted === false ? '#fff' : REJECT_TEXT
    })
  }, [decisions])

  async function applyContent(content: string) {
    if (!activeFilename) return
    setIsApplying(true)
    try { await applyChanges(activeFilename, content) }
    finally { setIsApplying(false) }
  }

  async function handleApply(decs: HunkDecision[]) {
    if (!proposal) return
    await applyContent(computeMergedContent(decs, hunks, originalContent, modifiedContent))
  }

  async function handleRejectAll() {
    if (!activeFilename) return
    setIsApplying(true)
    try { await rejectProposal(activeFilename) }
    finally { setIsApplying(false) }
  }

  async function handleAcceptAll() {
    if (hunks.length > 0) {
      await handleApply(hunks.map(() => ({ accepted: true as const })))
    } else {
      // Fallback: Monaco hasn't computed hunks yet (race), apply full proposal
      await applyContent(modifiedContent)
    }
  }

  function syncScroll(from: HTMLDivElement | null, to: HTMLDivElement | null) {
    if (syncingScroll.current || !from || !to) return
    syncingScroll.current = true
    to.scrollTop = from.scrollTop
    syncingScroll.current = false
  }

  const originalSegments = useMemo(() => buildAnnotatedContent(originalContent, hunks, 'original'), [originalContent, hunks])
  const modifiedSegments = useMemo(() => buildAnnotatedContent(modifiedContent, hunks, 'modified'), [modifiedContent, hunks])

  function renderPane(
    segments: ContentSegment[],
    side: 'original' | 'modified',
    scrollRef: React.MutableRefObject<HTMLDivElement | null>,
    peerRef: React.MutableRefObject<HTMLDivElement | null>,
  ) {
    return (
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
        <div ref={scrollRef} onScroll={() => syncScroll(scrollRef.current, peerRef.current)} style={{ flex: 1, overflowY: 'auto', background: 'var(--bg-1)' }}>
          <div style={{ padding: '24px 32px', maxWidth: 800, margin: '0 auto', width: '100%', boxSizing: 'border-box' }}>
            {segments.map((seg, i) => {
              if (seg.kind === 'callout') {
                const open = openCallouts[i] ?? (seg.inner.some(s => s.hunkIndex !== null) || seg.defaultOpen)
                return <InlineCalloutContainer key={i} title={seg.title} calloutType={seg.calloutType} permanent={seg.permanent} inner={seg.inner} side={side} open={open} onToggle={() => setOpenCallouts(prev => ({ ...prev, [i]: !open }))} hunks={hunks} decisions={decisions} setDecisions={setDecisions} />
              }
              if (seg.hunkIndex === null) return <div key={i}><MarkdownRenderer content={seg.text} compact /></div>
              const hunkIdx = seg.hunkIndex
              if (side === 'original') {
                const isPureDeletion = hunks[hunkIdx]?.modifiedEndLineNumber === 0
                return (
                  <div key={i} style={{ position: 'relative', background: 'rgba(220,38,38,0.10)', borderLeft: '3px solid rgba(200,60,60,0.55)', paddingLeft: 8, marginLeft: -11, paddingRight: isPureDeletion ? 140 : 0 }}>
                    {isPureDeletion && (
                      <div style={{ position: 'absolute', top: 4, right: 4, display: 'flex', alignItems: 'center', gap: 4 }}>
                        <button onClick={() => decide(hunkIdx, true)} style={hunkDecisionStyle('accept', decisions[hunkIdx]?.accepted ?? null)}>Accept</button>
                        <button onClick={() => decide(hunkIdx, false)} style={hunkDecisionStyle('reject', decisions[hunkIdx]?.accepted ?? null)}>Reject</button>
                      </div>
                    )}
                    <MarkdownRenderer content={seg.text} compact />
                  </div>
                )
              }
              return (
                <div key={i} style={{ position: 'relative', background: 'rgba(34,197,94,0.10)', borderLeft: '3px solid rgba(34,197,94,0.55)', paddingLeft: 8, marginLeft: -11, paddingRight: 140 }}>
                  <div style={{ position: 'absolute', top: 4, right: 4, display: 'flex', alignItems: 'center', gap: 4 }}>
                    <button onClick={() => decide(hunkIdx, true)} style={hunkDecisionStyle('accept', decisions[hunkIdx]?.accepted ?? null)}>Accept</button>
                    <button onClick={() => decide(hunkIdx, false)} style={hunkDecisionStyle('reject', decisions[hunkIdx]?.accepted ?? null)}>Reject</button>
                  </div>
                  <MarkdownRenderer content={seg.text} compact />
                </div>
              )
            })}
          </div>
        </div>
      </div>
    )
  }

  if (!proposal) return null

  const allDecided = decisions.length > 0 && decisions.every((d) => d.accepted !== null)

  return (
    <div style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
      {/* Toolbar */}
      <div
        style={{
          padding: '8px 16px',
          borderBottom: '1px solid var(--border)',
          display: 'flex',
          alignItems: 'center',
          gap: 10,
          background: 'var(--bg-2)',
        }}
      >
        <span style={{ fontSize: 12, color: 'var(--text-2)', flex: 1 }}>{proposal.description}</span>
        {allDecided && (
          <button onClick={() => handleApply(decisions)} disabled={isApplying} style={{ ...BTN_BASE_STYLE, background: isApplying ? 'rgba(255,255,255,0.08)' : '#2563eb' }}>
            {isApplying ? '...' : 'Apply selection'}
          </button>
        )}
        <button onClick={handleAcceptAll} disabled={isApplying} style={{ ...BTN_BASE_STYLE, background: isApplying ? 'rgba(255,255,255,0.08)' : '#16a34a' }}>
          {isApplying ? '...' : 'Accept all'}
        </button>
        <button onClick={handleRejectAll} disabled={isApplying} style={{ ...BTN_BASE_STYLE, background: isApplying ? 'rgba(255,255,255,0.08)' : '#dc2626' }}>
          Reject all
        </button>
        <button
          onClick={() => setIsPreview((v) => !v)}
          style={{ background: 'none', border: '1px solid var(--border-2)', borderRadius: 4, color: 'var(--text-2)', padding: '2px 10px', fontSize: 12, cursor: 'pointer' }}
        >
          {isPreview ? 'Edit' : 'Preview'}
        </button>
      </div>



      {/* Content area — Monaco always mounted; preview panels overlay it when active */}
      <div style={{ flex: 1, position: 'relative', overflow: 'hidden' }}>
        {/* Monaco DiffEditor */}
        <div style={{ position: 'absolute', inset: 0, pointerEvents: isPreview ? 'none' : 'auto' }}>
          <DiffEditor
            width="100%"
            height="100%"
            language="markdown"
            theme={theme === 'dark' ? 'vs-dark' : 'vs'}
            original={originalContent}
            modified={proposal.proposed_content}
            onMount={handleMount}
            options={{
              renderSideBySide: true,
              minimap: { enabled: false },
              wordWrap: 'on',
              fontSize: 14,
              scrollBeyondLastLine: false,
              diffWordWrap: 'on',
            }}
          />
        </div>
        {/* Preview panels overlay — z-index:101 sits above Monaco's view zone buttons (z-index:100) */}
        {isPreview && (
          <div style={{ position: 'absolute', inset: 0, zIndex: 101, display: 'flex', overflow: 'hidden', background: 'var(--bg-1)' }}>
            {renderPane(originalSegments, 'original', leftScrollRef, rightScrollRef)}
            <div style={{ width: 1, background: 'var(--border)', flexShrink: 0 }} />
            {renderPane(modifiedSegments, 'modified', rightScrollRef, leftScrollRef)}
          </div>
        )}
      </div>
    </div>
  )
}

// ─── Unified entry point ──────────────────────────────────────────────────────

export function FileView() {
  const activeFilename = useCourseStore((s) => s.activeFilename)
  const proposals = useCourseStore((s) => s.proposals)
  const files = useCourseStore((s) => s.files)
  const [isPreview, setIsPreview] = useState(false)
  const hasProposal = activeFilename ? !!proposals[activeFilename] : false
  const hasFile = files.some((f) => f.filename === activeFilename) || hasProposal

  useEffect(() => { if (hasProposal) setIsPreview(false) }, [hasProposal])

  if (!activeFilename || !hasFile) {
    return (
      <div
        style={{
          flex: 1,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          color: 'var(--text-3)',
          fontSize: 14,
        }}
      >
        Select a file from the sidebar
      </div>
    )
  }

  return hasProposal ? <DiffReview isPreview={isPreview} setIsPreview={setIsPreview} /> : <PlainEditor />
}
