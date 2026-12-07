/**
 * Normalizes malformed markdown from local LLMs/SLMs:
 * - Fixes enclosing title tags: '#Title## Understanding...' -> '# Understanding...'
 * - Fixes enclosing header tags: '##KeyPoints##' -> '## Key Points'
 * - Fixes missing space after hashes: '##KeyPoints' -> '## Key Points'
 * - Converts bullet characters (•, ●) to markdown lists ('- ')
 */
export function preprocessMarkdown(text: string): string {
  if (!text) return '';

  return text
    // 1. Fix enclosing title tags with title text on the same line:
    .replace(/^#{1,6}\s*Title\s*#{1,6}\s*:?\s*(.+)$/gim, '# $1')
    .replace(/^#{1,6}\s*Title\s*:\s*(.+)$/gim, '# $1')

    // 2. Fix enclosing tags alone on a line:
    .replace(/^(#{1,6})\s*([A-Za-z0-9_ ]+?)\s*#{1,6}\s*$/gm, (_, hashes, heading) => {
      const formatted = heading.replace(/([a-z])([A-Z])/g, '$1 $2').trim();
      return `${hashes} ${formatted}`;
    })

    // 3. Fix general enclosing tags with non-empty text after trailing hashes:
    .replace(/^(#{1,6})\s*([A-Za-z0-9_ ]+?)\s*#{1,6}\s*:?\s*([^#\s].*)$/gm, (_, hashes, heading, rest) => {
      const formatted = heading.replace(/([a-z])([A-Z])/g, '$1 $2').trim();
      return `${hashes} ${formatted}: ${rest}`;
    })

    // 4. Fix missing space after hashes at start of line:
    .replace(/^(#{1,6})([A-Za-z0-9])/gm, '$1 $2')

    // 5. Split CamelCase in standalone headings:
    .replace(/^(#{1,6}\s+)([A-Za-z]+)$/gm, (_, prefix, word) => {
      const splitWord = word.replace(/([a-z])([A-Z])/g, '$1 $2');
      return `${prefix}${splitWord}`;
    })

    // 6. Convert bullet characters like • or ● to markdown list syntax "- "
    .replace(/^[•●]\s+/gm, '- ');
}
