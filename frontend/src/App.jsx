import { useState, useRef, useEffect } from 'react';
import './App.css';

function App() {
  const [messages, setMessages] = useState([
    {
      id: 'welcome',
      type: 'bot',
      text: 'Hello! I am MedQuAD enhanced assistant. How can I help you with your medical queries today?',
      citations: [],
      isEmergency: false,
    }
  ]);
  const [inputValue, setInputValue] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const chatBottomRef = useRef(null);

  // Auto-scroll to bottom of chat
  useEffect(() => {
    chatBottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isTyping]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!inputValue.trim()) return;

    const userMsg = {
      id: Date.now().toString(),
      type: 'user',
      text: inputValue
    };

    setMessages(prev => [...prev, userMsg]);
    setInputValue('');
    setIsTyping(true);

    try {
      // In a real deployed environment, replace with the deployed FastAPI backend URL
      // If FastAPI runs locally, it stays localhost:8000
      const response = await fetch('http://localhost:8000/chat', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ query: userMsg.text })
      });

      if (!response.ok) {
        throw new Error('Network response was not ok');
      }

      const data = await response.json();
      
      const botMsg = {
        id: (Date.now() + 1).toString(),
        type: 'bot',
        text: data.answer,
        confidence: data.confidence,
        isEmergency: data.is_emergency,
        citations: data.citations || []
      };

      setMessages(prev => [...prev, botMsg]);
    } catch (error) {
      console.error('API Error:', error);
      setMessages(prev => [...prev, {
        id: (Date.now() + 1).toString(),
        type: 'bot',
        text: "I'm sorry, I'm having trouble connecting to the backend server. Please make sure the FastAPI server is running on port 8000."
      }]);
    } finally {
      setIsTyping(false);
    }
  };

  return (
    <div className="app-container glass-panel animate-fade-in">
      <header className="header">
        <div className="header-title">
          <div className="logo-icon">+</div>
          <div className="title-text">
            <h1>MedQuAD Assistant</h1>
            <p>AI Medical Intelligence</p>
          </div>
        </div>
        <div className="status-indicator">
          <div className="status-dot"></div>
          <span>System Online</span>
        </div>
      </header>

      <main className="chat-area">
        {messages.map((msg) => (
          <div key={msg.id} className={`message-wrapper ${msg.type} animate-fade-in`}>
            <div className="message-bubble">
              {msg.text.split('\n').map((line, i) => (
                <p key={i} style={{ minHeight: line ? 'auto' : '1em' }}>{line}</p>
              ))}
              
              {/* Emergency Alert */}
              {msg.isEmergency && (
                <div className="emergency-alert animate-fade-in">
                  <span>⚠️</span>
                  <span><strong>URGENT:</strong> Possible emergency detected. Please seek immediate professional medical attention.</span>
                </div>
              )}
              
              {/* Citations Box */}
              {msg.citations && msg.citations.length > 0 && (
                <div className="citations-box animate-fade-in">
                  <h4>Scientific Sources</h4>
                  {msg.citations.map((cite, idx) => (
                    <div key={idx} className="citation-item">
                      <a href={cite.url} target="_blank" rel="noreferrer">
                        {cite.title}
                      </a>
                      <div>{cite.journal} • {cite.date}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
            
            {msg.type === 'bot' && msg.id !== 'welcome' && (
              <div className="message-meta">
                <span>AI Generated</span>
                {msg.confidence && (
                  <span className={`confidence-badge confidence-${msg.confidence}`}>
                    {msg.confidence} Confidence
                  </span>
                )}
              </div>
            )}
          </div>
        ))}

        {isTyping && (
          <div className="message-wrapper bot animate-fade-in">
            <div className="message-bubble" style={{ width: 'fit-content', padding: '16px' }}>
              <div className="typing-indicator">
                <div className="typing-dot"></div>
                <div className="typing-dot"></div>
                <div className="typing-dot"></div>
              </div>
            </div>
          </div>
        )}
        
        <div ref={chatBottomRef} />
      </main>

      <footer className="input-area">
        <form onSubmit={handleSubmit} className="input-form">
          <input
            type="text"
            value={inputValue}
            onChange={(e) => setInputValue(e.target.value)}
            placeholder="Ask a medical question..."
            disabled={isTyping}
            autoFocus
          />
          <button type="submit" disabled={!inputValue.trim() || isTyping}>
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <line x1="22" y1="2" x2="11" y2="13"></line>
              <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
            </svg>
          </button>
        </form>
      </footer>
    </div>
  );
}

export default App;
