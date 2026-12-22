import { afterEach, expect, vi } from 'vitest'
import { cleanup } from '@testing-library/react'
import * as matchers from '@testing-library/jest-dom/matchers'

expect.extend(matchers)
window.scrollTo = vi.fn() as unknown as typeof window.scrollTo

afterEach(() => cleanup())
