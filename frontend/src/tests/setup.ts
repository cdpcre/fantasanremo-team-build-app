import { afterEach, expect, vi } from 'vitest'
import { cleanup } from '@testing-library/react'
import * as matchers from '@testing-library/jest-dom/matchers'

expect.extend(matchers)
// come Chrome recente: scrollTo restituisce una Promise
window.scrollTo = (() => Promise.resolve()) as unknown as typeof window.scrollTo

afterEach(() => cleanup())
