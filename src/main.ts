import {invoke} from '@tauri-apps/api/core'
import {listen} from '@tauri-apps/api/event'
import {EditorView, type ViewUpdate} from '@codemirror/view'
import {type EditorState} from '@codemirror/state'
import {undo, redo, undoDepth, redoDepth} from '@codemirror/commands'
import {openSearchPanel, closeSearchPanel, searchPanelOpen} from '@codemirror/search'
import {
  createElement, FileText, Files, Trash2, X, Plus, Undo2, Redo2, Search,
  WrapText, FileInput, type IconNode
} from 'lucide'
import {stateFor, counts, wrapping, wrapMode, type Doc, type Workspace} from './editor'

const el = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T
const icon = (node: IconNode) => createElement(node, {width: 16, height: 16, 'stroke-width': 1.7})
const button = (id: string) => el<HTMLButtonElement>(id)
const modal = el<HTMLDialogElement>('message')
const save = el<HTMLDialogElement>('save')
const format = el<HTMLSelectElement>('type')
const custom = el<HTMLInputElement>('custom')
const filename = el<HTMLInputElement>('filename')
const tabs = el('tabs')
const states = new Map<string, EditorState>()
const scrolls = new Map<string, number>()
const timers = new Map<string, number>()
const pending = new Map<string, number>()
const failed = new Map<string, string>()
let ws: Workspace
let view: EditorView
let queue = Promise.resolve()
let polling = false
let scrollTimer = 0
let countTimer = 0
const current = () => ws.docs.find(d => d.id === ws.active)!

function message(title: string, detail: string, destructive = false) {
  el('heading').textContent = title
  el('detail').textContent = detail
  button('cancel').hidden = !destructive
  button('confirm').textContent = destructive ? 'Delete' : 'OK'
  button('confirm').className = destructive ? 'danger' : 'primary'
  modal.returnValue = ''
  modal.showModal()
  return new Promise<boolean>(resolve => modal.addEventListener('close',
    () => resolve(modal.returnValue === 'ok'), {once: true}))
}

// Serialise mutations, including native dialogs. Never replace live editor
// states with a snapshot returned while the user was still typing.
type Action = {type: string; id?: string; [key: string]: unknown}
function send(action: Action) {
  const id = action.id ?? ''
  const editing = action.type === 'edit'
  if (editing) pending.set(id, (pending.get(id) ?? 0) + 1)
  queue = queue.then(async () => {
    try {
      const result = await invoke<Workspace | null>('execute', {action})
      if (editing) {
        failed.delete(id)
        const d = ws.docs.find(d => d.id === id)
        if (d?.path && action.text != null) d.dirty = true
      }
      if (result) render(result)
    } catch (e) {
      if (editing) failed.set(id, String(e))
      else await message('Notebook of Alexandria', String(e))
    } finally {
      if (editing) pending.set(id, (pending.get(id) ?? 1) - 1)
      if (ws) status()
    }
  })
  return queue
}

function record(text: boolean) {
  const id = ws.active
  const {anchor, head} = view.state.selection.main
  const scroll = view.scrollDOM.scrollTop
  scrolls.set(id, scroll)
  void send({type: 'edit', id, anchor, head, scroll,
    text: text || failed.has(id) ? view.state.doc.toString() : null})
  if (text && current().path) {
    clearTimeout(timers.get(id))
    timers.set(id, window.setTimeout(() => send({type: 'flush', id}), 250))
  }
}

function status() {
  const d = current()
  const err = failed.get(d.id)
  const busy = pending.get(d.id) || d.dirty
  const conflict = d.warning?.includes('no longer exists') ? 'File missing' : 'File conflict'
  const label = err ? 'Save failed' : d.warning ? conflict : busy ? 'Saving…' : d.path ? 'Saved' : 'Temp'
  el('status').textContent = label
  el('status').className = err || d.warning ? 'error' : busy ? 'busy' : d.path ? 'saved' : ''
  el('warning').hidden = !(err || d.warning)
  el('warning').textContent = err ? 'Recovery copy could not be saved. ' + err : d.warning
}

function position() {
  const pos = view.state.selection.main.head
  const line = view.state.doc.lineAt(pos)
  const col = Array.from(line.text.slice(0, pos - line.from)).length + 1
  el('position').textContent = 'Ln ' + line.number + ', Col ' + col
  button('undo').disabled = !undoDepth(view.state)
  button('redo').disabled = !redoDepth(view.state)
}

function recount() {
  const {size, chars, words} = counts(view.state, current())
  const n = (i: number) => i.toLocaleString('en-GB')
  el('size').textContent = n(size) + ' B'
  el('words').textContent = n(words) + (words === 1 ? ' word' : ' words')
  el('chars').textContent = n(chars) + (chars === 1 ? ' character' : ' characters')
}

function updated(update: ViewUpdate) {
  if (!update.docChanged && !update.selectionSet) return
  record(update.docChanged)
  position()
  if (update.docChanged) {
    status()
    clearTimeout(countTimer)
    countTimer = window.setTimeout(recount, 75)
  }
}

function render(next: Workspace) {
  const switching = ws?.active !== next.active
  const wrapChanged = ws?.wrap !== next.wrap
  if (view && switching) {
    clearTimeout(scrollTimer)
    states.set(ws.active, view.state)
    scrolls.set(ws.active, view.scrollDOM.scrollTop)
  }
  ws = next
  const d = current()
  if (switching) {
    const state = states.get(d.id) ?? stateFor(d, ws.wrap, updated)
    if (view) view.setState(state)
    else {
      view = new EditorView({state, parent: el('editor')})
      view.scrollDOM.addEventListener('scroll', () => {
        clearTimeout(scrollTimer)
        scrollTimer = window.setTimeout(() => record(false), 120)
      })
    }
    for (const id of states.keys()) if (!ws.docs.some(doc => doc.id === id)) {
      states.delete(id)
      scrolls.delete(id)
      failed.delete(id)
      pending.delete(id)
      clearTimeout(timers.get(id))
      timers.delete(id)
    }
    view.focus()
    const top = scrolls.get(d.id) ?? d.scroll
    view.requestMeasure({read: () => top, write: value => {
      if (ws.active === d.id) view.scrollDOM.scrollTop = value
    }})
    position()
    recount()
  }
  if (switching || wrapChanged) {
    view.dispatch({effects: wrapping.reconfigure(wrapMode(ws.wrap))})
    button('wrap').setAttribute('aria-pressed', String(ws.wrap))
  }
  el('name').textContent = d.name
  el('name').title = d.path ?? 'Temporary document'
  el('count').textContent = String(ws.docs.length)
  if (switching || !drag) drawTabs()
  if (switching) tabs.querySelector('.active')?.scrollIntoView({block: 'nearest'})
}

async function close(d: Doc) {
  if (failed.has(d.id)) {
    await message('Cannot close safely', 'The recovery copy could not be saved. Use Save As… first.')
    return
  }
  if (!d.path && !await message('Delete temporary document?',
    '“' + d.name + '” will be removed from this workspace permanently.', true)) return
  await send({type: 'close', id: d.id, delete: !d.path})
}

function tool(title: string, node: IconNode, click: () => void) {
  const b = document.createElement('button')
  b.title = title
  b.ariaLabel = title
  b.append(icon(node))
  b.onclick = click
  return b
}

function drawTabs() {
  tabs.replaceChildren(...ws.docs.map(d => {
    const row = document.createElement('div')
    row.className = 'tab' + (d.id === ws.active ? ' active' : '') + (d.warning ? ' conflict' : '')
    const name = tool(d.path ?? d.name, FileText, () => {
      if (d.id !== ws.active) void send({type: 'select', id: d.id})
      else view.focus()
    })
    name.className = 'tabName'
    name.setAttribute('aria-current', String(d.id === ws.active))
    const label = document.createElement('span')
    label.textContent = d.name
    name.append(label)
    name.onpointerdown = e => startDrag(e, row, d.id)
    row.append(name, tool('Duplicate', Files, () => send({type: 'duplicate', id: d.id})),
      tool(d.path ? 'Close' : 'Delete temporary document', d.path ? X : Trash2, () => close(d)))
    return row
  }))
}

// Pointer events leave Tauri's native drag and drop free for external files.
let drag: string | null = null
function startDrag(e: PointerEvent, row: HTMLElement, id: string) {
  if (e.button !== 0) return
  const target = e.currentTarget as HTMLElement
  target.setPointerCapture(e.pointerId)
  target.onpointermove = ev => {
    if (!drag && Math.abs(ev.clientY - e.clientY) < 5) return
    drag = id
    row.classList.add('moving')
    const other = document.elementFromPoint(ev.clientX, ev.clientY)?.closest('.tab')
    if (!other || row === other) return
    const before = other.getBoundingClientRect().top < row.getBoundingClientRect().top
    // Move the sibling to preserve pointer capture on the dragged element.
    while (row.previousElementSibling && before && other.compareDocumentPosition(row) & Node.DOCUMENT_POSITION_FOLLOWING)
      row.after(row.previousElementSibling)
    while (row.nextElementSibling && !before && row.compareDocumentPosition(other) & Node.DOCUMENT_POSITION_FOLLOWING)
      row.before(row.nextElementSibling)
  }
  target.onlostpointercapture = () => {
    target.onpointermove = null
    if (!drag) return
    drag = null
    target.onclick = null
    row.classList.remove('moving')
    const to = [...tabs.children].indexOf(row)
    if (to >= 0) void send({type: 'move', id, to})
  }
}

function saveAs() {
  const d = current()
  const match = d.name.match(/^(.+)\.([^.]+)$/)
  filename.value = match?.[1] ?? d.name
  const ext = match?.[2] ?? 'txt'
  format.value = ['txt','md'].includes(ext) ? ext : ''
  custom.value = format.value ? '' : ext
  format.dispatchEvent(new Event('change'))
  save.returnValue = ''
  save.onclose = () => {
    if (save.returnValue !== 'save') return
    const suffix = format.value || custom.value.trim().replace(/^\.+/, '')
    if (!suffix || !filename.value.trim()) return void message('Invalid file name', 'Enter a name and extension.')
    void send({type: 'saveAs', id: d.id, name: filename.value.trim() + '.' + suffix})
  }
  save.showModal()
  filename.select()
}
format.onchange = () => {
  el('customLabel').hidden = !!format.value
  custom.required = !format.value
}

const actions: Record<string, () => void> = {
  new: () => send({type: 'new'}),
  save: saveAs,
  wrap: () => send({type: 'wrap'}),
  undo: () => { undo(view); view.focus() },
  redo: () => { redo(view); view.focus() },
  find: () => { if (searchPanelOpen(view.state)) closeSearchPanel(view); else openSearchPanel(view) }
}
for (const [id, node] of Object.entries({new: Plus, undo: Undo2, redo: Redo2, find: Search, wrap: WrapText})) {
  const b = button(id)
  b.prepend(icon(node))
  b.ariaLabel = b.title
  b.onclick = actions[id]
}
el('dropHint').prepend(icon(FileInput))
window.addEventListener('keydown', e => {
  if (e.altKey && e.code === 'KeyZ' && !e.isComposing && !document.querySelector('dialog[open]')) {
    e.preventDefault()
    actions.wrap()
  }
})

async function start() {
  await send({type: 'restore'})
  await listen<string>('menu', ({payload}) => {
    if (!modal.open && !save.open && !view.composing) actions[payload]?.()
  })
  await listen<boolean>('hover', ({payload}) => { el('drop').hidden = !payload })
  await listen<string[]>('files', ({payload}) => {
    el('drop').hidden = true
    for (const path of payload) void send({type: 'open', path})
  })
  window.setInterval(async () => {
    if (polling || !ws.docs.some(d => d.path)) return
    polling = true
    await send({type: 'poll'})
    polling = false
  }, 1000)
}
void start().catch(e => message('Cannot start the editor', String(e)))
