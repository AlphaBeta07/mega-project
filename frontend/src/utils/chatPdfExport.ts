import { jsPDF } from 'jspdf';
import { getFeatureDisplayTitle } from '../config/features';
import { preprocessMarkdown } from './markdown';

export interface ChatPdfMessage {
  role: string;
  content: string;
  display_title?: string;
  feature?: string;
}

export interface ChatPdfSource {
  id?: string;
  filename?: string;
  title?: string;
}

export interface ExportChatPdfOptions {
  messages: ChatPdfMessage[];
  notebookTitle?: string;
  sessionTitle?: string;
  sources?: ChatPdfSource[];
  authorName?: string;
}

export interface ChatPdfBuildResult {
  doc: jsPDF;
  filename: string;
  pageCount: number;
}

type TextStyle = 'normal' | 'bold' | 'italic' | 'code';

interface InlineSegment {
  text: string;
  style: TextStyle;
}

interface PositionedToken {
  text: string;
  style: TextStyle;
  width: number;
}

const WINANSI_REPLACEMENTS: Array<[RegExp, string]> = [
  [/[\u2018\u2019\u201A\u2032]/g, "'"],
  [/[\u201C\u201D\u201E\u2033]/g, '"'],
  [/\u2014/g, ' -- '],
  [/[\u2013\u2212]/g, '-'],
  [/\u2026/g, '...'],
  [/[\u2022\u25CF\u25E6\u2023\u2219]/g, '-'],
  [/\u2192|\u2794|\u27A1/g, '->'],
  [/\u2190/g, '<-'],
  [/\u21D2/g, '=>'],
  [/\u2194/g, '<->'],
  [/\u00D7/g, 'x'],
  [/\u00F7/g, '/'],
  [/\u2264/g, '<='],
  [/\u2265/g, '>='],
  [/\u2260/g, '!='],
  [/\u2248/g, '~='],
  [/\u221E/g, 'infinity'],
  [/\u03C0/g, 'pi'],
  [/[\u2713\u2714\u2705]/g, '[OK]'],
  [/[\u2717\u2718\u274C]/g, '[X]'],
  [/\u00A0/g, ' '],
  [/(?:\u200B|\u200C|\u200D|\uFEFF|\uFE0E|\uFE0F)/g, ''],
];

/**
 * Normalizes Unicode characters outside jsPDF's standard WinAnsi font encoding
 * so standard PDF fonts render cleanly without corrupted glyphs.
 */
export function sanitizePdfText(input: string, preserveWhitespace = false): string {
  if (!input) return '';
  let text = input;
  for (const [pattern, replacement] of WINANSI_REPLACEMENTS) {
    text = text.replace(pattern, replacement);
  }
  // Keep printable ASCII + WinAnsi Latin-1 supplement (U+00A0..U+00FF)
  text = text.replace(/[^\t\n\r\x20-\x7E\xA0-\xFF]/g, '');
  if (!preserveWhitespace) {
    text = text.replace(/[ \t]{2,}/g, ' ');
  } else {
    text = text.replace(/\t/g, '  ');
  }
  return text;
}

function formatReadableMarkdownLinks(text: string): string {
  return text
    .replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_m, label: string, url: string) => {
      const cleanLabel = label.trim();
      const cleanUrl = url.trim();
      if (!cleanUrl || cleanLabel === cleanUrl) return cleanLabel || cleanUrl;
      return `${cleanLabel} (${cleanUrl})`;
    })
    .replace(/~~([^~]+)~~/g, '$1');
}

function stripInlineMarkdown(text: string): string {
  return sanitizePdfText(
    formatReadableMarkdownLinks(text)
      .replace(/`([^`]+)`/g, '$1')
      .replace(/\*\*([^*]+)\*\*/g, '$1')
      .replace(/__([^_]+)__/g, '$1')
      .replace(/\*([^*\n]+)\*/g, '$1')
      .replace(/(^|[\s(])_([^_\n]+)_(?=[\s).,!?:;]|$)/g, '$1$2')
  );
}

function parseInlineSegments(rawText: string): InlineSegment[] {
  const text = formatReadableMarkdownLinks(rawText);
  const segments: InlineSegment[] = [];
  let i = 0;
  let plainBuf = '';

  const flushPlain = () => {
    if (plainBuf.length > 0) {
      const clean = sanitizePdfText(plainBuf);
      if (clean.length > 0) {
        segments.push({ text: clean, style: 'normal' });
      }
      plainBuf = '';
    }
  };

  while (i < text.length) {
    const ch = text[i];

    // Inline code: `code`
    if (ch === '`') {
      const closeIdx = text.indexOf('`', i + 1);
      if (closeIdx > i + 1) {
        flushPlain();
        const codeContent = sanitizePdfText(text.slice(i + 1, closeIdx), true);
        if (codeContent.length > 0) {
          segments.push({ text: codeContent, style: 'code' });
        }
        i = closeIdx + 1;
        continue;
      }
    }

    // Bold: **text** or __text__
    if ((ch === '*' && text[i + 1] === '*') || (ch === '_' && text[i + 1] === '_')) {
      const delim = text.slice(i, i + 2);
      const closeIdx = text.indexOf(delim, i + 2);
      if (closeIdx > i + 2) {
        flushPlain();
        const boldContent = sanitizePdfText(text.slice(i + 2, closeIdx));
        if (boldContent.length > 0) {
          segments.push({ text: boldContent, style: 'bold' });
        }
        i = closeIdx + 2;
        continue;
      }
    }

    // Italic: *text*
    if (ch === '*' && text[i + 1] !== undefined && !/\s/.test(text[i + 1])) {
      const closeIdx = text.indexOf('*', i + 1);
      if (closeIdx > i + 1 && !/\s/.test(text[closeIdx - 1])) {
        flushPlain();
        const italicContent = sanitizePdfText(text.slice(i + 1, closeIdx));
        if (italicContent.length > 0) {
          segments.push({ text: italicContent, style: 'italic' });
        }
        i = closeIdx + 1;
        continue;
      }
    }

    // Italic: _text_ (word-boundary safe so snake_case identifiers stay intact)
    if (
      ch === '_' &&
      (i === 0 || /[\s(]/.test(text[i - 1])) &&
      text[i + 1] !== undefined &&
      !/[\s_]/.test(text[i + 1])
    ) {
      const closeIdx = text.indexOf('_', i + 1);
      if (
        closeIdx > i + 1 &&
        !/\s/.test(text[closeIdx - 1]) &&
        (closeIdx + 1 === text.length || /[\s).,!?:;]/.test(text[closeIdx + 1]))
      ) {
        flushPlain();
        const italicContent = sanitizePdfText(text.slice(i + 1, closeIdx));
        if (italicContent.length > 0) {
          segments.push({ text: italicContent, style: 'italic' });
        }
        i = closeIdx + 1;
        continue;
      }
    }

    plainBuf += ch;
    i += 1;
  }

  flushPlain();
  return segments;
}

function buildSafeFilename(title: string): string {
  const base = sanitizePdfText(title)
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 50);
  const dateStamp = new Date().toISOString().slice(0, 10);
  return `${base || 'studysnap-chat'}-report-${dateStamp}.pdf`;
}

function isTableSeparatorLine(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes('|') || !trimmed.includes('-')) return false;
  return /^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$/.test(trimmed);
}

function parseTableRow(line: string): string[] {
  let trimmed = line.trim();
  if (trimmed.startsWith('|')) trimmed = trimmed.slice(1);
  if (trimmed.endsWith('|')) trimmed = trimmed.slice(0, -1);
  return trimmed.split('|').map((cell) => cell.trim());
}

/**
 * Builds a structured, paginated A4 PDF report for the provided chat messages.
 */
export function buildChatPdf(options: ExportChatPdfOptions): ChatPdfBuildResult {
  const {
    messages,
    notebookTitle = 'Untitled notebook',
    sessionTitle,
    sources = [],
    authorName,
  } = options;

  if (!messages || messages.length === 0) {
    throw new Error('No chat messages available to export.');
  }

  const doc = new jsPDF({
    orientation: 'portrait',
    unit: 'pt',
    format: 'a4',
    compress: true,
  });

  const pageWidth = doc.internal.pageSize.getWidth();
  const pageHeight = doc.internal.pageSize.getHeight();
  const marginX = 44;
  const marginTop = 52;
  const marginBottom = 48;
  const contentWidth = pageWidth - marginX * 2;
  const maxY = pageHeight - marginBottom;

  const cleanDocTitle = sanitizePdfText(notebookTitle.trim() || sessionTitle?.trim() || 'StudySnap AI Chat Report');
  const cleanSessionTitle = sessionTitle ? sanitizePdfText(sessionTitle.trim()) : '';
  const generatedAt = new Date().toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });

  doc.setDocumentProperties({
    title: `${cleanDocTitle} - Chat Report`,
    subject: 'StudySnap AI Chat Export',
    author: authorName ? sanitizePdfText(authorName) : 'StudySnap AI',
    creator: 'StudySnap AI',
  });

  let y = 34;

  const addNewPage = () => {
    doc.addPage();
    y = marginTop;
  };

  const ensureSpace = (neededHeight: number) => {
    if (y + neededHeight > maxY) {
      addNewPage();
    }
  };

  const applyFontStyle = (style: TextStyle, fontSize: number, color: [number, number, number]) => {
    if (style === 'code') {
      doc.setFont('courier', 'normal');
      doc.setFontSize(Math.max(fontSize - 0.6, 8));
      doc.setTextColor(15, 23, 42);
      return;
    }
    doc.setFont('helvetica', style === 'normal' ? 'normal' : style);
    doc.setFontSize(fontSize);
    doc.setTextColor(color[0], color[1], color[2]);
  };

  const wrapRichSegments = (
    segments: InlineSegment[],
    maxWidth: number,
    fontSize: number
  ): PositionedToken[][] => {
    const lines: PositionedToken[][] = [];
    let currentLine: PositionedToken[] = [];
    let currentWidth = 0;

    const finalizeLine = () => {
      while (currentLine.length > 0 && /^\s+$/.test(currentLine[currentLine.length - 1].text)) {
        currentLine.pop();
      }
      if (currentLine.length > 0) {
        lines.push(currentLine);
      }
      currentLine = [];
      currentWidth = 0;
    };

    for (const seg of segments) {
      applyFontStyle(seg.style, fontSize, [30, 41, 59]);
      const pieces = seg.text.split(/(\s+)/).filter((part) => part.length > 0);

      for (const piece of pieces) {
        const isSpace = /^\s+$/.test(piece);
        if (isSpace && currentLine.length === 0) {
          continue;
        }

        const w = doc.getTextWidth(piece);

        if (currentWidth + w <= maxWidth) {
          currentLine.push({ text: piece, style: seg.style, width: w });
          currentWidth += w;
          continue;
        }

        if (currentLine.length > 0) {
          finalizeLine();
        }

        if (isSpace) {
          continue;
        }

        if (w > maxWidth) {
          const splitChunks = doc.splitTextToSize(piece, maxWidth) as string[];
          splitChunks.forEach((chunk, idx) => {
            const chunkW = doc.getTextWidth(chunk);
            if (idx < splitChunks.length - 1) {
              lines.push([{ text: chunk, style: seg.style, width: chunkW }]);
            } else {
              currentLine = [{ text: chunk, style: seg.style, width: chunkW }];
              currentWidth = chunkW;
            }
          });
        } else {
          currentLine = [{ text: piece, style: seg.style, width: w }];
          currentWidth = w;
        }
      }
    }

    finalizeLine();
    return lines;
  };

  const renderRichText = (
    rawText: string,
    startX: number,
    maxWidth: number,
    fontSize = 10,
    lineHeight = 14.5,
    baseColor: [number, number, number] = [30, 41, 59],
    forceItalic = false
  ) => {
    const segments = parseInlineSegments(rawText).map((seg) =>
      forceItalic && seg.style === 'normal' ? { ...seg, style: 'italic' as const } : seg
    );
    const wrappedLines = wrapRichSegments(segments, maxWidth, fontSize);

    for (const line of wrappedLines) {
      ensureSpace(lineHeight);
      let cursorX = startX;
      for (const token of line) {
        if (token.style === 'code' && token.text.trim().length > 0) {
          doc.setFillColor(241, 245, 249);
          doc.roundedRect(
            cursorX - 1.5,
            y - fontSize * 0.8,
            token.width + 3,
            fontSize * 1.08,
            2,
            2,
            'F'
          );
        }
        applyFontStyle(token.style, fontSize, baseColor);
        doc.text(token.text, cursorX, y);
        cursorX += token.width;
      }
      y += lineHeight;
    }
  };

  // --- Cover / Report Header ---
  doc.setFillColor(234, 179, 8);
  doc.rect(0, 0, pageWidth, 6, 'F');

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(8.5);
  doc.setTextColor(180, 83, 9);
  doc.text('STUDYSNAP AI  |  CHAT REPORT', marginX, y);
  y += 22;

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(18);
  doc.setTextColor(15, 23, 42);
  const titleLines = doc.splitTextToSize(cleanDocTitle, contentWidth) as string[];
  for (const tLine of titleLines) {
    doc.text(tLine, marginX, y);
    y += 22;
  }
  y += 2;

  // Metadata Box
  const metaLines: string[] = [];
  const authorSuffix = authorName ? `   |   Student: ${sanitizePdfText(authorName)}` : '';
  metaLines.push(`Generated: ${sanitizePdfText(generatedAt)}${authorSuffix}`);

  const userMsgCount = messages.filter((m) => m.role === 'user').length;
  const aiMsgCount = messages.length - userMsgCount;
  const topicSuffix =
    cleanSessionTitle && cleanSessionTitle.toLowerCase() !== cleanDocTitle.toLowerCase()
      ? `   |   Topic: ${cleanSessionTitle}`
      : '';
  metaLines.push(
    `Conversation: ${messages.length} messages (${userMsgCount} prompts, ${aiMsgCount} responses)${topicSuffix}`
  );

  const sourceNames = sources
    .map((s) => sanitizePdfText((s.filename || s.title || '').trim()))
    .filter(Boolean);
  if (sourceNames.length > 0) {
    const visibleSources = sourceNames.slice(0, 8);
    const extraCount = sourceNames.length - visibleSources.length;
    const sourcesStr =
      visibleSources.join(', ') + (extraCount > 0 ? `, and ${extraCount} more` : '');
    metaLines.push(`Sources (${sourceNames.length}): ${sourcesStr}`);
  }

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.8);
  const wrappedMetaLines: string[] = [];
  for (const ml of metaLines) {
    const split = doc.splitTextToSize(ml, contentWidth - 24) as string[];
    wrappedMetaLines.push(...split);
  }

  const metaBoxHeight = wrappedMetaLines.length * 12.5 + 16;
  doc.setFillColor(248, 250, 252);
  doc.setDrawColor(226, 232, 240);
  doc.setLineWidth(0.75);
  doc.roundedRect(marginX, y, contentWidth, metaBoxHeight, 6, 6, 'FD');

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.8);
  doc.setTextColor(71, 85, 105);
  let metaY = y + 16;
  for (const ml of wrappedMetaLines) {
    doc.text(ml, marginX + 12, metaY);
    metaY += 12.5;
  }
  y += metaBoxHeight + 18;

  // --- Helper Renderers for Assistant Markdown Blocks ---
  const renderCodeBlock = (codeLines: string[], language: string) => {
    const innerWidth = contentWidth - 20;
    const codeLineHeight = 11.5;
    doc.setFont('courier', 'normal');
    doc.setFontSize(8.5);

    const expandedLines: string[] = [];
    for (const rawLine of codeLines) {
      const sanitized = sanitizePdfText(rawLine, true);
      if (sanitized.length === 0) {
        expandedLines.push('');
      } else {
        const split = doc.splitTextToSize(sanitized, innerWidth) as string[];
        expandedLines.push(...split);
      }
    }

    if (expandedLines.length === 0) return;

    let idx = 0;
    let isFirstChunk = true;

    while (idx < expandedLines.length) {
      const firstBaselineOffset = isFirstChunk && language ? 24 : 15;
      const bottomPad = 10;
      const available = maxY - y;
      const minNeeded = firstBaselineOffset + bottomPad;

      if (available < minNeeded) {
        addNewPage();
      }

      const maxFitLines = Math.max(
        1,
        1 + Math.floor((maxY - y - firstBaselineOffset - bottomPad) / codeLineHeight)
      );
      const chunk = expandedLines.slice(idx, idx + maxFitLines);
      const boxHeight = firstBaselineOffset + (chunk.length - 1) * codeLineHeight + bottomPad;

      doc.setFillColor(241, 245, 249);
      doc.setDrawColor(203, 213, 225);
      doc.setLineWidth(0.6);
      doc.roundedRect(marginX, y, contentWidth, boxHeight, 4, 4, 'FD');

      if (isFirstChunk && language) {
        doc.setFont('helvetica', 'bold');
        doc.setFontSize(7.5);
        doc.setTextColor(100, 116, 139);
        doc.text(sanitizePdfText(language.toUpperCase()), marginX + 10, y + 12);
      }

      let codeY = y + firstBaselineOffset;
      doc.setFont('courier', 'normal');
      doc.setFontSize(8.5);
      doc.setTextColor(30, 41, 59);
      for (const cl of chunk) {
        if (cl.length > 0) {
          doc.text(cl, marginX + 10, codeY);
        }
        codeY += codeLineHeight;
      }

      y += boxHeight + 6;
      idx += chunk.length;
      isFirstChunk = false;
    }
  };

  const renderMarkdownTable = (rows: string[][]) => {
    if (rows.length === 0) return;
    const colCount = Math.max(...rows.map((r) => r.length));
    if (colCount <= 0) return;

    const normalizedRows = rows.map((r) => {
      const padded = [...r];
      while (padded.length < colCount) padded.push('');
      return padded.slice(0, colCount).map((c) => stripInlineMarkdown(c));
    });

    // Compute proportional column widths
    const weights = new Array<number>(colCount).fill(8);
    for (const row of normalizedRows) {
      row.forEach((cell, cIdx) => {
        weights[cIdx] = Math.max(weights[cIdx], Math.min(cell.length, 42));
      });
    }
    const totalWeight = weights.reduce((sum, w) => sum + w, 0) || colCount;
    const colWidths = weights.map((w) => Math.max(48, (w / totalWeight) * contentWidth));
    const widthSum = colWidths.reduce((sum, w) => sum + w, 0);
    const scale = contentWidth / widthSum;
    const scaledWidths = colWidths.map((w) => w * scale);

    const cellLineHeight = 12;
    const headerRow = normalizedRows[0];

    const drawRow = (cells: string[], isHeader: boolean, rowIndex: number) => {
      doc.setFont('helvetica', isHeader ? 'bold' : 'normal');
      doc.setFontSize(8.8);

      const wrappedCells = cells.map((cell, cIdx) => {
        const innerW = Math.max(20, scaledWidths[cIdx] - 10);
        return cell ? (doc.splitTextToSize(cell, innerW) as string[]) : [''];
      });

      const maxLines = Math.max(1, ...wrappedCells.map((lines) => lines.length));
      const rowHeight = maxLines * cellLineHeight + 10;

      if (y + rowHeight > maxY) {
        addNewPage();
        if (!isHeader) {
          drawRow(headerRow, true, 0);
        }
      }

      let cellX = marginX;
      for (let cIdx = 0; cIdx < colCount; cIdx++) {
        const cellW = scaledWidths[cIdx];
        if (isHeader) {
          doc.setFillColor(241, 245, 249);
        } else if (rowIndex % 2 === 1) {
          doc.setFillColor(250, 251, 253);
        } else {
          doc.setFillColor(255, 255, 255);
        }
        doc.setDrawColor(203, 213, 225);
        doc.setLineWidth(0.5);
        doc.rect(cellX, y, cellW, rowHeight, 'FD');

        doc.setFont('helvetica', isHeader ? 'bold' : 'normal');
        doc.setFontSize(8.8);
        doc.setTextColor(isHeader ? 15 : 51, isHeader ? 23 : 65, isHeader ? 42 : 85);

        let textY = y + 13;
        for (const line of wrappedCells[cIdx]) {
          if (line) {
            doc.text(line, cellX + 5, textY);
          }
          textY += cellLineHeight;
        }
        cellX += cellW;
      }
      y += rowHeight;
    };

    ensureSpace(32);
    drawRow(headerRow, true, 0);
    for (let rIdx = 1; rIdx < normalizedRows.length; rIdx++) {
      drawRow(normalizedRows[rIdx], false, rIdx);
    }
    y += 8;
  };

  const renderAssistantMarkdown = (rawContent: string) => {
    const normalized = preprocessMarkdown(rawContent).replace(/\r\n/g, '\n');
    const lines = normalized.split('\n');
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();

      if (trimmed === '') {
        y += 4;
        i += 1;
        continue;
      }

      // 1. Fenced code block
      const fenceMatch = line.match(/^\s*```(.*)$/);
      if (fenceMatch) {
        const lang = fenceMatch[1].trim();
        const codeLines: string[] = [];
        i += 1;
        while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) i += 1; // consume closing ```
        renderCodeBlock(codeLines, lang);
        continue;
      }

      // 2. Horizontal rule
      if (/^\s*([-*_])(?:\s*\1){2,}\s*$/.test(line)) {
        ensureSpace(12);
        doc.setDrawColor(226, 232, 240);
        doc.setLineWidth(0.6);
        doc.line(marginX, y + 3, pageWidth - marginX, y + 3);
        y += 12;
        i += 1;
        continue;
      }

      // 3. Heading
      const headingMatch = line.match(/^(#{1,6})\s+(.+)$/);
      if (headingMatch) {
        const level = headingMatch[1].length;
        const headingText = stripInlineMarkdown(headingMatch[2]);
        const fontSize = level === 1 ? 13.5 : level === 2 ? 12 : level === 3 ? 11 : 10.2;
        const lineHeight = fontSize * 1.32;

        doc.setFont('helvetica', 'bold');
        doc.setFontSize(fontSize);
        const wrapped = doc.splitTextToSize(headingText, contentWidth) as string[];
        ensureSpace(wrapped.length * lineHeight + 24);

        y += level === 1 ? 6 : 4;
        doc.setTextColor(15, 23, 42);
        for (const hl of wrapped) {
          doc.text(hl, marginX, y);
          y += lineHeight;
        }
        if (level === 1) {
          doc.setDrawColor(226, 232, 240);
          doc.setLineWidth(0.6);
          doc.line(marginX, y - 5, pageWidth - marginX, y - 5);
          y += 4;
        } else {
          y += 2;
        }
        i += 1;
        continue;
      }

      // 4. Markdown table
      if (
        line.includes('|') &&
        i + 1 < lines.length &&
        isTableSeparatorLine(lines[i + 1])
      ) {
        const tableRows: string[][] = [parseTableRow(line)];
        i += 2; // skip header + separator
        while (i < lines.length && lines[i].trim() !== '' && lines[i].includes('|')) {
          tableRows.push(parseTableRow(lines[i]));
          i += 1;
        }
        renderMarkdownTable(tableRows);
        continue;
      }

      // 5. Blockquote
      const quoteMatch = line.match(/^\s*>\s?(.*)$/);
      if (quoteMatch) {
        const quoteLines: string[] = [];
        while (i < lines.length) {
          const m = lines[i].match(/^\s*>\s?(.*)$/);
          if (!m) break;
          quoteLines.push(m[1]);
          i += 1;
        }
        const combinedQuote = quoteLines.filter(Boolean).join(' ');
        if (combinedQuote) {
          const quoteWidth = contentWidth - 16;
          const segments = parseInlineSegments(combinedQuote).map((seg) =>
            seg.style === 'normal' ? { ...seg, style: 'italic' as const } : seg
          );
          const wrapped = wrapRichSegments(segments, quoteWidth, 9.8);
          const lineH = 14;
          for (const wLine of wrapped) {
            ensureSpace(lineH + 2);
            doc.setFillColor(248, 250, 252);
            doc.rect(marginX + 3, y - 10, contentWidth - 3, lineH, 'F');
            doc.setFillColor(148, 163, 184);
            doc.rect(marginX, y - 10, 2.5, lineH, 'F');
            let cursorX = marginX + 12;
            for (const token of wLine) {
              applyFontStyle(token.style, 9.8, [71, 85, 105]);
              doc.text(token.text, cursorX, y);
              cursorX += token.width;
            }
            y += lineH;
          }
          y += 4;
        }
        continue;
      }

      // 6. List item (unordered or ordered)
      const listMatch = line.match(/^(\s*)([-*+]|\d+[.)])\s+(.+)$/);
      if (listMatch) {
        const indentChars = listMatch[1].length;
        const marker = listMatch[2];
        const itemText = listMatch[3];
        const isOrdered = /^\d+[.)]$/.test(marker);
        const indentPx = Math.min(Math.floor(indentChars / 2), 4) * 14;
        const markerX = marginX + indentPx + 4;
        const textX = markerX + (isOrdered ? 18 : 12);
        const itemMaxWidth = contentWidth - (textX - marginX);

        ensureSpace(15);
        if (isOrdered) {
          doc.setFont('helvetica', 'bold');
          doc.setFontSize(9.8);
          doc.setTextColor(71, 85, 105);
          doc.text(sanitizePdfText(marker), markerX, y);
        } else {
          doc.setFillColor(100, 116, 139);
          doc.circle(markerX + 2, y - 3.2, 1.7, 'F');
        }

        renderRichText(itemText, textX, itemMaxWidth, 10, 14.5, [30, 41, 59]);
        y += 2;
        i += 1;
        continue;
      }

      // 7. Standard paragraph line
      renderRichText(line, marginX, contentWidth, 10, 14.5, [30, 41, 59]);
      y += 2;
      i += 1;
    }
  };

  const renderUserCard = (rawContent: string) => {
    const cleanPrompt = sanitizePdfText(rawContent.trim());
    if (!cleanPrompt) return;

    const cardPaddingX = 12;
    const innerWidth = contentWidth - cardPaddingX * 2;
    const lineHeight = 14.5;

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(10);
    const wrapped = doc.splitTextToSize(cleanPrompt, innerWidth) as string[];

    const firstBaselineOffset = 30;
    const bottomPad = 11;
    const totalHeight = firstBaselineOffset + (wrapped.length - 1) * lineHeight + bottomPad;

    // Keep short/medium user cards together on one page when possible
    if (totalHeight <= maxY - marginTop && y + totalHeight > maxY) {
      addNewPage();
    }

    let idx = 0;
    let isFirstChunk = true;

    while (idx < wrapped.length) {
      const topOffset = isFirstChunk ? firstBaselineOffset : 18;
      const minNeeded = topOffset + bottomPad;
      if (y + minNeeded > maxY) {
        addNewPage();
      }

      const maxLines = Math.max(
        1,
        1 + Math.floor((maxY - y - topOffset - bottomPad) / lineHeight)
      );
      const chunk = wrapped.slice(idx, idx + maxLines);
      const chunkHeight = topOffset + (chunk.length - 1) * lineHeight + bottomPad;

      doc.setFillColor(255, 251, 235);
      doc.setDrawColor(253, 230, 138);
      doc.setLineWidth(0.6);
      doc.roundedRect(marginX, y, contentWidth, chunkHeight, 5, 5, 'FD');

      doc.setFillColor(234, 179, 8);
      doc.rect(marginX, y, 3, chunkHeight, 'F');

      if (isFirstChunk) {
        doc.setFont('helvetica', 'bold');
        doc.setFontSize(8);
        doc.setTextColor(180, 83, 9);
        doc.text('YOU', marginX + cardPaddingX, y + 15);
      }

      let textY = y + topOffset;
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(10);
      doc.setTextColor(30, 41, 59);
      for (const line of chunk) {
        doc.text(line, marginX + cardPaddingX, textY);
        textY += lineHeight;
      }

      y += chunkHeight + 10;
      idx += chunk.length;
      isFirstChunk = false;
    }
  };

  // --- Render Conversation Messages ---
  messages.forEach((msg, index) => {
    if (msg.role === 'user') {
      const visiblePrompt = msg.display_title || getFeatureDisplayTitle(msg.content);
      renderUserCard(visiblePrompt);
    } else {
      ensureSpace(34);
      doc.setFillColor(234, 179, 8);
      doc.circle(marginX + 3.5, y - 3, 3, 'F');
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(9);
      doc.setTextColor(15, 23, 42);
      doc.text('STUDYSNAP AI', marginX + 12, y);
      y += 16;

      renderAssistantMarkdown(msg.content || '');
      y += 6;
    }

    if (index < messages.length - 1) {
      ensureSpace(14);
      doc.setDrawColor(226, 232, 240);
      doc.setLineWidth(0.5);
      doc.line(marginX, y, pageWidth - marginX, y);
      y += 14;
    }
  });

  // --- Running Header (Pages 2+) & Footer (All Pages) ---
  const totalPages = doc.getNumberOfPages();
  for (let p = 1; p <= totalPages; p++) {
    doc.setPage(p);

    if (p > 1) {
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(8);
      doc.setTextColor(148, 163, 184);
      const headerTitle =
        cleanDocTitle.length > 55 ? `${cleanDocTitle.slice(0, 52)}...` : cleanDocTitle;
      doc.text(headerTitle, marginX, 26);
      doc.text('StudySnap AI Chat Report', pageWidth - marginX, 26, { align: 'right' });
      doc.setDrawColor(226, 232, 240);
      doc.setLineWidth(0.4);
      doc.line(marginX, 33, pageWidth - marginX, 33);
    }

    doc.setDrawColor(226, 232, 240);
    doc.setLineWidth(0.4);
    doc.line(marginX, pageHeight - 34, pageWidth - marginX, pageHeight - 34);

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8);
    doc.setTextColor(100, 116, 139);
    doc.text(`StudySnap AI  |  ${sanitizePdfText(generatedAt)}`, marginX, pageHeight - 20);
    doc.text(`Page ${p} of ${totalPages}`, pageWidth - marginX, pageHeight - 20, { align: 'right' });
  }

  return {
    doc,
    filename: buildSafeFilename(cleanDocTitle),
    pageCount: totalPages,
  };
}

/**
 * Generates and downloads the PDF report of the current chat conversation.
 */
export function exportChatToPdf(options: ExportChatPdfOptions): { filename: string; pageCount: number } {
  const { doc, filename, pageCount } = buildChatPdf(options);
  doc.save(filename);
  return { filename, pageCount };
}
