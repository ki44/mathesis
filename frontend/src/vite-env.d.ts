/// <reference types="vite/client" />

// Node's `global` is used by the vitest tests; @types/node is not installed.
declare const global: typeof globalThis
