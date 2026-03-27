import React, { useState, useRef, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Bot, User, Mic, Square, Upload as UploadIcon, Send, Copy, Download, FileAudio, Menu, X, PlusCircle } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
// @ts-ignore
import html2pdf from 'html2pdf.js';
import { Link } from 'react-router-dom';

type Message = {
    id: string;
    role: 'user' | 'assistant';
    content: string;
    isAudio?: boolean;
    fileName?: string;
    isLoading?: boolean;
    loadingText?: string;
};

type Session = {
    id: string;
    title: string;
    date: string;
    messages: Message[];
};

export default function AINotes() {
    const [sessions, setSessions] = useState<Session[]>([]);
    const [currentSessionId, setCurrentSessionId] = useState<string>('');
    const [messages, setMessages] = useState<Message[]>([]);
    const [input, setInput] = useState('');
    const [isSidebarOpen, setIsSidebarOpen] = useState(false);

    // Audio Recording States
    const [isRecording, setIsRecording] = useState(false);
    const [recordingTime, setRecordingTime] = useState(0);
    const mediaRecorderRef = useRef<MediaRecorder | null>(null);
    const audioChunksRef = useRef<Blob[]>([]);
    const timerIntervalRef = useRef<number | null>(null);

    const fileInputRef = useRef<HTMLInputElement>(null);
    const messagesEndRef = useRef<HTMLDivElement>(null);

    // Initialize/Load Sessions from LocalStorage
    useEffect(() => {
        const saved = localStorage.getItem('ainotes_sessions');
        if (saved) {
            const parsed = JSON.parse(saved);
            setSessions(parsed);
            if (parsed.length > 0) {
                setCurrentSessionId(parsed[0].id);
                setMessages(parsed[0].messages);
            } else {
                createNewSession();
            }
        } else {
            createNewSession();
        }
    }, []);

    // Save Sessions
    useEffect(() => {
        if (sessions.length > 0) {
            localStorage.setItem('ainotes_sessions', JSON.stringify(sessions));
        }
    }, [sessions]);

    // Update current session's messages
    useEffect(() => {
        if (currentSessionId && messages.length > 0) {
            setSessions(prev => prev.map(s => {
                if (s.id === currentSessionId) {
                    // Update title based on first assistant interaction or file upload
                    let newTitle = s.title;
                    if (s.title === 'New Lecture' && messages.length > 1) {
                        const firstFile = messages.find(m => m.fileName);
                        if (firstFile && firstFile.fileName) {
                            newTitle = firstFile.fileName;
                        } else {
                            const firstUserMsg = messages.find(m => m.role === 'user' && !m.isAudio);
                            if (firstUserMsg) newTitle = firstUserMsg.content.substring(0, 30) + '...';
                        }
                    }
                    return { ...s, messages, title: newTitle };
                }
                return s;
            }));
        }
    }, [messages, currentSessionId]);

    useEffect(() => {
        scrollToBottom();
    }, [messages]);

    const scrollToBottom = () => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    };

    const createNewSession = () => {
        const newSession: Session = {
            id: Date.now().toString(),
            title: 'New Lecture',
            date: new Date().toLocaleDateString(),
            messages: [{
                id: Date.now().toString(),
                role: 'assistant',
                content: 'Hello! I am your AI Lecture Assistant. Upload an audio recording or record live to generate structured notes.'
            }]
        };
        setSessions(prev => [newSession, ...prev]);
        setCurrentSessionId(newSession.id);
        setMessages(newSession.messages);
        if (window.innerWidth < 768) setIsSidebarOpen(false);
    };

    const loadSession = (id: string) => {
        const s = sessions.find(s => s.id === id);
        if (s) {
            setCurrentSessionId(s.id);
            setMessages(s.messages);
        }
        if (window.innerWidth < 768) setIsSidebarOpen(false);
    };

    const startRecording = async () => {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            mediaRecorderRef.current = new MediaRecorder(stream);
            audioChunksRef.current = [];

            mediaRecorderRef.current.ondataavailable = (e) => {
                if (e.data.size > 0) audioChunksRef.current.push(e.data);
            };

            mediaRecorderRef.current.onstop = async () => {
                const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/webm' });
                // We'll wrap the webm into a File object for processing
                const file = new File([audioBlob], 'recording.webm', { type: 'audio/webm' });
                await handleFileUpload(file);

                // Keep the tracks to stop them
                stream.getTracks().forEach(track => track.stop());
            };

            mediaRecorderRef.current.start();
            setIsRecording(true);
            setRecordingTime(0);
            timerIntervalRef.current = window.setInterval(() => {
                setRecordingTime(prev => prev + 1);
            }, 1000);
        } catch (err) {
            console.error('Error accessing microphone', err);
            alert('Could not access microphone.');
        }
    };

    const stopRecording = () => {
        if (mediaRecorderRef.current && isRecording) {
            mediaRecorderRef.current.stop();
            setIsRecording(false);
            if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
        }
    };

    const formatTime = (secs: number) => {
        const m = Math.floor(secs / 60).toString().padStart(2, '0');
        const s = (secs % 60).toString().padStart(2, '0');
        return `${m}:${s}`;
    };

    const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
        if (e.target.files && e.target.files.length > 0) {
            const file = e.target.files[0];
            await handleFileUpload(file);
        }
    };

    const handleFileUpload = async (file: File) => {
        // Add user message for file
        const userMsgId = Date.now().toString();
        const userMsg: Message = {
            id: userMsgId,
            role: 'user',
            content: `Uploaded: ${file.name}`,
            isAudio: true,
            fileName: file.name
        };

        const loadingMsgId = (Date.now() + 1).toString();
        const loadingMsg: Message = {
            id: loadingMsgId,
            role: 'assistant',
            content: '',
            isLoading: true,
            loadingText: 'Transcribing and generating notes...'
        };

        setMessages(prev => [...prev, userMsg, loadingMsg]);

        try {
            const formData = new FormData();
            formData.append('file', file);

            const response = await fetch('http://localhost:8000/api/upload_audio', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const errText = await response.text();
                throw new Error(errText || 'Transcription failed');
            }

            const data = await response.json();
            const notes = data.notes;

            // Replace loading message with result
            setMessages(prev => prev.map(m => m.id === loadingMsgId ? {
                id: loadingMsgId,
                role: 'assistant',
                content: notes,
                isLoading: false
            } : m));

        } catch (error: any) {
            console.error(error);
            setMessages(prev => prev.map(m => m.id === loadingMsgId ? {
                id: loadingMsgId,
                role: 'assistant',
                content: `**Error:** ${error.message || 'Something went wrong.'}`,
                isLoading: false
            } : m));
        }
    };

    const handleSendMessage = async () => {
        if (!input.trim()) return;

        const userMsg: Message = { id: Date.now().toString(), role: 'user', content: input };
        const loadingMsgId = (Date.now() + 1).toString();
        const loadingMsg: Message = { id: loadingMsgId, role: 'assistant', content: '', isLoading: true, loadingText: 'Thinking...' };

        setMessages(prev => [...prev, userMsg, loadingMsg]);
        setInput('');

        try {
            // Build conversation history for context
            const history = messages
                .filter(m => !m.isLoading)
                .map(m => ({
                    role: m.role,
                    content: m.isAudio ? `[User uploaded audio: ${m.fileName}]` : m.content
                }));

            history.push({ role: 'user', content: userMsg.content });

            const chatRes = await fetch('http://localhost:8000/api/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    messages: history
                })
            });

            if (!chatRes.ok) throw new Error('API fetch failed');

            const chatData = await chatRes.json();
            const responseText = chatData.response;

            setMessages(prev => prev.map(m => m.id === loadingMsgId ? {
                id: loadingMsgId,
                role: 'assistant',
                content: responseText,
                isLoading: false
            } : m));

        } catch (error: any) {
            setMessages(prev => prev.map(m => m.id === loadingMsgId ? {
                id: loadingMsgId,
                role: 'assistant',
                content: `**Error:** Could not generate response.`,
                isLoading: false
            } : m));
        }
    };

    const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
        if (e.key === 'Enter') handleSendMessage();
    };

    const handleCopy = (text: string) => {
        navigator.clipboard.writeText(text);
    };

    const handleDownloadPDF = (content: string, title?: string) => {
        const tempDiv = document.createElement('div');
        tempDiv.innerHTML = `
            <div style="font-family: Arial, sans-serif; padding: 20px; color: #000;">
                <h1 style="color: #2563eb; margin-bottom: 20px;">${title || 'AI Generated Notes'}</h1>
                <div style="line-height: 1.6; white-space: pre-wrap;">
                    ${content.replace(/## /g, '<h2>').replace(/# /g, '<h1>').replace(/\*\*(.*?)\*\*/g, '<b>$1</b>')}
                </div>
            </div>
        `;

        const opt = {
            margin: 1,
            filename: `${title || 'Lecture_Notes'}.pdf`,
            image: { type: 'jpeg' as const, quality: 0.98 },
            html2canvas: { scale: 2 },
            jsPDF: { unit: 'in' as const, format: 'letter', orientation: 'portrait' as const }
        };

        html2pdf().from(tempDiv).set(opt).save();
    };


    return (
        <div className="flex h-screen bg-[#0F1117] text-gray-200 overflow-hidden font-sans">

            {/* Dark Sidebar overlay on mobile */}
            {isSidebarOpen && (
                <div
                    className="fixed inset-0 bg-black/50 z-40 md:hidden"
                    onClick={() => setIsSidebarOpen(false)}
                />
            )}

            {/* Sidebar */}
            <aside
                className={`fixed md:relative z-50 h-full w-72 bg-[#1A1D24] border-r border-[#2A2E39] flex flex-col transition-transform duration-300 md:translate-x-0 ${isSidebarOpen ? 'translate-x-0' : '-translate-x-full'
                    }`}
            >
                <div className="flex items-center justify-between p-4 border-b border-[#2A2E39]">
                    <div className="flex items-center gap-2">
                        <Link to="/">
                            <div className="font-bold text-xl tracking-tight text-white drop-shadow-sm flex items-center gap-1">
                                Notes<span className="text-blue-500">Pathv</span>
                            </div>
                        </Link>
                    </div>
                    <button className="md:hidden text-gray-400 hover:text-white" onClick={() => setIsSidebarOpen(false)}>
                        <X className="w-5 h-5" />
                    </button>
                </div>

                <div className="p-3">
                    <button
                        onClick={createNewSession}
                        className="w-full flex items-center gap-2 text-sm font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-lg p-3 transition-colors"
                    >
                        <PlusCircle className="w-4 h-4" />
                        New Lecture Notes
                    </button>
                </div>

                <div className="flex-1 overflow-y-auto w-full">
                    <div className="px-3 pb-2 text-xs font-semibold text-gray-500 uppercase tracking-wider">
                        Saved Lectures
                    </div>
                    <ul className="space-y-1 px-2">
                        {sessions.map((s) => (
                            <li key={s.id}>
                                <button
                                    onClick={() => loadSession(s.id)}
                                    className={`w-full text-left px-3 py-2.5 rounded-lg text-sm flex flex-col transition-colors ${currentSessionId === s.id ? 'bg-[#2A2E39] text-white' : 'text-gray-400 hover:bg-[#20242D] hover:text-gray-200'
                                        }`}
                                >
                                    <span className="truncate font-medium">{s.title}</span>
                                    <span className="text-[10px] text-gray-500 mt-0.5">{s.date}</span>
                                </button>
                            </li>
                        ))}
                    </ul>
                </div>

                <div className="p-4 border-t border-[#2A2E39] flex items-center gap-3">
                    <div className="w-8 h-8 rounded-full bg-blue-600 flex items-center justify-center text-white shrink-0">
                        <User className="w-4 h-4" />
                    </div>
                    <div className="flex flex-col text-sm truncate">
                        <span className="font-medium text-white">Student</span>
                        <span className="text-xs text-gray-500">Pro features enabled</span>
                    </div>
                </div>
            </aside>

            {/* Main Chat Area */}
            <main className="flex-1 flex flex-col h-full bg-[#0F1117] relative">

                {/* Header Navbar */}
                <header className="h-16 border-b border-[#2A2E39] flex items-center justify-between px-4 shrink-0 bg-[#0F1117]/80 backdrop-blur-md sticky top-0 z-30">
                    <div className="flex items-center gap-3">
                        <button
                            className="text-gray-400 hover:text-white md:hidden"
                            onClick={() => setIsSidebarOpen(true)}
                        >
                            <Menu className="w-5 h-5" />
                        </button>
                        <h2 className="font-semibold text-gray-200">
                            {sessions.find(s => s.id === currentSessionId)?.title || 'AI Note Generator'}
                        </h2>
                    </div>
                    <div className="flex items-center gap-2">
                        <div className="hidden sm:flex items-center gap-1 px-3 py-1 rounded-full bg-[#1A1D24] border border-[#2A2E39] text-xs text-gray-400">
                            <Bot className="w-3.5 h-3.5 text-blue-500" />
                            <span>Powered by Groq Whisper & LLaMA 3</span>
                        </div>
                    </div>
                </header>

                {/* Chat History */}
                <div className="flex-1 overflow-y-auto p-4 md:p-8 space-y-6 pb-36">
                    {messages.length === 1 && messages[0].role === 'assistant' && (
                        <div className="flex flex-col items-center justify-center h-full max-w-2xl mx-auto mt-10 text-center space-y-6">
                            <div className="w-20 h-20 bg-blue-600/20 rounded-full flex items-center justify-center border border-blue-500/30">
                                <Bot className="w-10 h-10 text-blue-500" />
                            </div>
                            <h1 className="text-3xl font-bold text-white">Lecture → Notes AI</h1>
                            <p className="text-gray-400 max-w-md">
                                Upload a recorded lecture or record directly from your microphone. I'll automatically generate highly structured notes.
                            </p>
                            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 w-full mt-8">
                                <button
                                    onClick={() => fileInputRef.current?.click()}
                                    className="p-4 rounded-xl border border-[#2A2E39] bg-[#1A1D24] hover:bg-[#20242D] transition-colors flex flex-col items-center gap-3"
                                >
                                    <FileAudio className="w-6 h-6 text-indigo-400" />
                                    <span className="font-medium">Upload Audio/Video</span>
                                    <span className="text-xs text-gray-500">MP3, M4A, WAV, MP4</span>
                                </button>
                                <button
                                    onClick={startRecording}
                                    className="p-4 rounded-xl border border-[#2A2E39] bg-[#1A1D24] hover:bg-[#20242D] transition-colors flex flex-col items-center gap-3"
                                >
                                    <Mic className="w-6 h-6 text-rose-400" />
                                    <span className="font-medium">Record Lecture</span>
                                    <span className="text-xs text-gray-500">Live Voice to Notes</span>
                                </button>
                            </div>
                        </div>
                    )}

                    <AnimatePresence initial={false}>
                        {messages.filter(m => !(m.role === 'assistant' && messages.length === 1)).map((msg) => (
                            <motion.div
                                key={msg.id}
                                initial={{ opacity: 0, y: 10 }}
                                animate={{ opacity: 1, y: 0 }}
                                className={`flex gap-4 max-w-4xl mx-auto ${msg.role === 'assistant' ? '' : 'flex-row-reverse'}`}
                            >
                                {/* Avatar */}
                                <div className={`w-8 h-8 flex-shrink-0 rounded-full flex items-center justify-center mt-1 ${msg.role === 'assistant' ? 'bg-blue-600' : 'bg-gray-600'
                                    }`}>
                                    {msg.role === 'assistant' ? <Bot className="w-5 h-5 text-white" /> : <User className="w-5 h-5 text-white" />}
                                </div>

                                {/* Message Bubble */}
                                <div className={`flex flex-col gap-2 max-w-[85%] ${msg.role === 'assistant' ? 'items-start' : 'items-end'
                                    }`}>
                                    <div className={`p-4 rounded-2xl ${msg.role === 'user'
                                        ? 'bg-blue-600 text-white rounded-tr-sm'
                                        : 'bg-[#1A1D24] border border-[#2A2E39] text-gray-200 rounded-tl-sm'
                                        }`}>

                                        {msg.isLoading ? (
                                            <div className="flex items-center gap-3 text-sm text-gray-400">
                                                <div className="flex gap-1">
                                                    <div className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-bounce" style={{ animationDelay: '0ms' }} />
                                                    <div className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-bounce" style={{ animationDelay: '150ms' }} />
                                                    <div className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-bounce" style={{ animationDelay: '300ms' }} />
                                                </div>
                                                {msg.loadingText}
                                            </div>
                                        ) : msg.isAudio ? (
                                            <div className="flex items-center gap-2 font-medium">
                                                <FileAudio className="w-5 h-5 text-indigo-300" />
                                                <span>{msg.content}</span>
                                            </div>
                                        ) : (
                                            <div className="text-[15px] leading-relaxed [&>h1]:text-2xl [&>h1]:font-bold [&>h1]:mb-4 [&>h1]:text-white [&>h2]:text-xl [&>h2]:font-bold [&>h2]:mt-6 [&>h2]:mb-3 [&>h2]:text-blue-400 [&>h3]:text-lg [&>h3]:font-bold [&>h3]:mt-4 [&>h3]:mb-2 [&>ul]:list-disc [&>ul]:ml-6 [&>ul]:mb-4 [&>ul]:space-y-1 [&>ol]:list-decimal [&>ol]:ml-6 [&>ol]:mb-4 [&>p]:mb-4 [&>strong]:text-white [&>hr]:my-6 [&>hr]:border-[#2A2E39] [&>blockquote]:border-l-4 [&>blockquote]:border-blue-500 [&>blockquote]:pl-4 [&>blockquote]:italic [&>blockquote]:text-gray-400">
                                                <ReactMarkdown>{msg.content}</ReactMarkdown>
                                            </div>
                                        )}
                                    </div>

                                    {/* Action Buttons for Assistant response */}
                                    {msg.role === 'assistant' && !msg.isLoading && (
                                        <div className="flex items-center gap-2 mt-1">
                                            <button
                                                onClick={() => handleCopy(msg.content)}
                                                className="flex items-center gap-1.5 text-xs text-gray-400 hover:text-white bg-[#1A1D24] hover:bg-[#2A2E39] border border-[#2A2E39] px-2.5 py-1.5 rounded-md transition-colors"
                                            >
                                                <Copy className="w-3.5 h-3.5" /> Copy
                                            </button>
                                            <button
                                                onClick={() => handleDownloadPDF(msg.content, sessions.find(s => s.id === currentSessionId)?.title)}
                                                className="flex items-center gap-1.5 text-xs text-gray-400 hover:text-white bg-[#1A1D24] hover:bg-[#2A2E39] border border-[#2A2E39] px-2.5 py-1.5 rounded-md transition-colors"
                                            >
                                                <Download className="w-3.5 h-3.5" /> PDF
                                            </button>
                                        </div>
                                    )}
                                </div>
                            </motion.div>
                        ))}
                    </AnimatePresence>

                    <div ref={messagesEndRef} />
                </div>

                {/* Input Area */}
                <div className="absolute bottom-0 left-0 w-full bg-gradient-to-t from-[#0F1117] via-[#0F1117] to-transparent pt-10 pb-6 px-4">
                    <div className="max-w-4xl mx-auto bg-[#1A1D24] border border-[#2A2E39] rounded-2xl p-2 shadow-2xl flex flex-col gap-2 relative">

                        {/* Recording Indicator */}
                        {isRecording && (
                            <motion.div
                                initial={{ opacity: 0, y: 10 }}
                                animate={{ opacity: 1, y: 0 }}
                                className="bg-rose-500/10 border border-rose-500/20 text-rose-500 rounded-lg px-4 py-3 flex items-center justify-between mx-2 mt-2"
                            >
                                <div className="flex items-center gap-3">
                                    <div className="w-2 h-2 rounded-full bg-rose-500 animate-pulse" />
                                    <span className="font-medium text-sm">Recording Lecture...</span>
                                    <span className="font-mono text-sm">{formatTime(recordingTime)}</span>
                                </div>
                                <button
                                    onClick={stopRecording}
                                    className="bg-rose-500 hover:bg-rose-600 text-white rounded-md px-3 py-1.5 text-sm font-medium flex items-center gap-1.5 transition-colors"
                                >
                                    <Square className="w-3.5 h-3.5 fill-current" /> Stop & Process
                                </button>
                            </motion.div>
                        )}


                        <div className="flex items-center gap-2 w-full p-1">
                            {/* Upload Button */}
                            <input
                                type="file"
                                accept="audio/*,video/mp4,.mp4"
                                className="hidden"
                                ref={fileInputRef}
                                onChange={handleFileChange}
                            />
                            <button
                                onClick={() => fileInputRef.current?.click()}
                                className="p-2.5 text-gray-400 hover:text-white hover:bg-[#2A2E39] rounded-xl transition-colors shrink-0"
                                title="Upload Audio"
                                disabled={isRecording}
                            >
                                <UploadIcon className="w-5 h-5" />
                            </button>

                            {/* Mic Button */}
                            <button
                                onClick={isRecording ? stopRecording : startRecording}
                                className={`p-2.5 rounded-xl transition-colors shrink-0 ${isRecording
                                    ? 'bg-rose-500/20 text-rose-500 hover:bg-rose-500/30'
                                    : 'text-gray-400 hover:text-white hover:bg-[#2A2E39]'
                                    }`}
                                title={isRecording ? "Stop Recording" : "Record Live"}
                            >
                                <Mic className={`w-5 h-5 ${isRecording ? 'animate-pulse' : ''}`} />
                            </button>

                            {/* Text Input */}
                            <input
                                type="text"
                                value={input}
                                onChange={(e) => setInput(e.target.value)}
                                onKeyDown={handleKeyDown}
                                disabled={isRecording}
                                placeholder="Ask about the lecture or send audio..."
                                className="flex-1 bg-transparent border-none focus:ring-0 text-white placeholder-gray-500 text-[15px] px-2 py-2 min-w-0"
                            />

                            {/* Send Button */}
                            <button
                                onClick={handleSendMessage}
                                disabled={!input.trim() || isRecording}
                                className="p-2.5 bg-blue-600 hover:bg-blue-700 disabled:bg-[#2A2E39] disabled:text-gray-500 text-white rounded-xl transition-colors shrink-0 flex items-center justify-center disabled:opacity-50"
                            >
                                <Send className="w-5 h-5" />
                            </button>
                        </div>
                    </div>
                    {/* <div className="text-center mt-3 text-[11px] text-gray-500">
                        AI can make mistakes. Please verify important lecture concepts.
                    </div> */}
                </div>

            </main>
        </div>
    );
}
