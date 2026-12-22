const token = nome => `rgb(var(--${nome}) / <alpha-value>)`

/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      // valori in src/index.css: cambiano tra tema chiaro e scuro
      colors: {
        fondo: token('fondo'),
        carta: token('carta'),
        testo: token('testo'),
        tenue: token('tenue'),
        linea: token('linea'),
        blu: token('blu'),
        // uguali nei due temi
        riviera: '#1238D6',
        notte: '#0B1B5A',
        mimosa: '#FFD426',
        garofano: '#FF5C77',
      },
      fontFamily: {
        sans: ['Schibsted Grotesk Variable', 'system-ui', 'sans-serif'],
        titolo: ['Anybody Variable', 'Schibsted Grotesk Variable', 'sans-serif'],
      },
      maxWidth: { pagina: '72rem' },
    },
  },
  plugins: [],
}
