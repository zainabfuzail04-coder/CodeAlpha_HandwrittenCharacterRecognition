/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      colors: {
        brand: {
          violet: '#7C5CFF',
          cyan: '#22D3EE',
          success: '#34D399',
          warning: '#FBBF24',
          error: '#FB7185',
        },
      },
      borderRadius: {
        card: '16px',
      },
    },
  },
  plugins: [],
}
