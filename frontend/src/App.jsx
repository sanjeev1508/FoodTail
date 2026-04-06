import { useState, useEffect } from 'react';
import axios from 'axios';
import { Send, Database, Cpu, Activity, Settings } from 'lucide-react';
import './index.css';

const API_BASE = "http://localhost:8000/api";

export default function App() {
  const [messages, setMessages] = useState([{
    role: 'system', 
    text: "Welcome to the ML Dataset Intelligence Agent. Please provide your ML project idea or specify features you want to modify."
  }]);
  
  const [input, setInput] = useState('');
  const [mode, setMode] = useState('real'); // or 'hybrid'
  
  const [datasetShape, setDatasetShape] = useState([0,0]);
  const [previewData, setPreviewData] = useState([]);
  const [previewCols, setPreviewCols] = useState([]);
  const [loading, setLoading] = useState(false);

  const fetchPreview = async () => {
    try {
      const res = await axios.get(`${API_BASE}/preview`);
      if (res.data.data) {
        setPreviewData(res.data.data);
        setPreviewCols(res.data.columns);
        setDatasetShape(res.data.shape);
      }
    } catch(e) {
      console.error(e);
    }
  };

  const handleSend = async () => {
    if(!input.trim()) return;
    
    const userMsg = input.trim();
    setMessages(prev => [...prev, {role: 'user', text: userMsg}]);
    setInput('');
    setLoading(true);
    
    // Determine if it's initialization or a chat update
    try {
      if (datasetShape[0] === 0) {
        // Initialization Step
        setMessages(prev => [...prev, {role: 'system', text: `Initiating sequence... Mode: ${mode === 'real' ? 'Strict Real Data' : 'Hybrid/Synthetic'}. Discovering and merging datasets...`}]);
        
        const res = await axios.post(`${API_BASE}/init_dataset`, {
          prompt: userMsg,
          mode: mode,
          task: "classification"
        });
        
        if (res.data.status === 'error') {
            setMessages(prev => [...prev, {
              role: 'system', 
              text: `Search failed: ${res.data.error}. ${res.data.suggestion || ''}`
            }]);
        } else {
            setMessages(prev => [...prev, {role: 'system', text: res.data.message}]);
        }
      } else {
        // Modification Step
        setMessages(prev => [...prev, {role: 'system', text: `Applying modification...`}]);
        const res = await axios.post(`${API_BASE}/chat`, { message: userMsg });
        setMessages(prev => [...prev, {role: 'system', text: res.data.reply}]);
      }
      
      // Update the right panel
      await fetchPreview();
      
    } catch(err) {
      setMessages(prev => [...prev, {role: 'system', text: `Error: ${err.response?.data?.detail || err.message}`}]);
    }
    
    setLoading(false);
  };

  return (
    <div style={{ display: 'flex', height: '100vh', width: '100vw', padding: '16px', gap: '16px' }}>
      
      {/* Left Panel: Conversation & Controls */}
      <div className="glass" style={{ width: '400px', display: 'flex', flexDirection: 'column', padding: '20px' }}>
        
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '24px' }}>
          <Activity color="var(--accent)" />
          <h2 style={{ fontSize: '1.2rem', fontWeight: 600 }}>Agent Console</h2>
        </div>
        
        {/* Mode Toggle */}
        <div style={{ display: 'flex', background: 'rgba(0,0,0,0.4)', borderRadius: '8px', padding: '4px', marginBottom: '16px' }}>
          <button 
            onClick={() => setMode('real')}
            style={{ flex: 1, padding: '8px', borderRadius: '4px', border: 'none', background: mode === 'real' ? 'var(--accent)' : 'transparent', color: 'white', cursor: 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px', fontSize: '0.85rem' }}
          >
            <Database size={14} /> Strict Real Data
          </button>
          <button 
            onClick={() => setMode('hybrid')}
            style={{ flex: 1, padding: '8px', borderRadius: '4px', border: 'none', background: mode === 'hybrid' ? 'var(--accent)' : 'transparent', color: 'white', cursor: 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px', fontSize: '0.85rem' }}
          >
            <Cpu size={14} /> Hybrid Mix
          </button>
        </div>

        {/* Chat History */}
        <div style={{ flex: 1, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '12px', paddingRight: '4px', marginBottom: '16px' }}>
          {messages.map((m, i) => (
            <div key={i} style={{
              alignSelf: m.role === 'user' ? 'flex-end' : 'flex-start',
              background: m.role === 'user' ? 'var(--accent)' : 'rgba(255,255,255,0.05)',
              padding: '10px 14px',
              borderRadius: '8px',
              maxWidth: '85%',
              border: m.role === 'user' ? 'none' : '1px solid var(--panel-border)',
              fontSize: '0.9rem',
              lineHeight: '1.4'
            }}>
              {m.text}
            </div>
          ))}
          {loading && <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>Agent is thinking...</div>}
        </div>

        {/* Input Box */}
        <div style={{ display: 'flex', gap: '8px' }}>
          <input 
            type="text" 
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleSend()}
            placeholder="E.g., Drop account_number..."
            style={{ flex: 1, background: 'rgba(0,0,0,0.4)', border: '1px solid var(--panel-border)', borderRadius: '6px', padding: '10px 14px', color: 'white', outline: 'none' }}
          />
          <button 
            onClick={handleSend}
            disabled={loading}
            style={{ background: 'var(--accent)', border: 'none', borderRadius: '6px', width: '42px', display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'white', cursor: 'pointer' }}
          >
            <Send size={18} />
          </button>
        </div>
      </div>

      {/* Right Panel: Data Visualization */}
      <div className="glass" style={{ flex: 1, display: 'flex', flexDirection: 'column', padding: '20px', overflow: 'hidden' }}>
        
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '20px' }}>
          <h2 style={{ fontSize: '1.2rem', fontWeight: 600 }}>Master Dataset Preview</h2>
          <div style={{ display: 'flex', gap: '16px', fontSize: '0.9rem', color: 'var(--text-muted)' }}>
            <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}><Database size={16}/> Rows: <strong style={{color:'white'}}>{datasetShape[0]}</strong></span>
            <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}><Settings size={16}/> Cols: <strong style={{color:'white'}}>{datasetShape[1]}</strong></span>
          </div>
        </div>

        {datasetShape[0] === 0 ? (
          <div style={{ flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)', flexDirection: 'column', gap: '12px' }}>
            <Database size={48} opacity={0.3} />
            <p>Your merged dataset will appear here.</p>
          </div>
        ) : (
          <div style={{ flex: 1, overflow: 'auto', border: '1px solid var(--panel-border)', borderRadius: '8px' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.85rem' }}>
              <thead style={{ position: 'sticky', top: 0, background: '#1c1f26', zIndex: 1 }}>
                <tr>
                  {previewCols.map((c, i) => (
                    <th key={i} style={{ padding: '12px', borderBottom: '1px solid var(--panel-border)', fontWeight: 600, color: 'var(--accent-hover)' }}>{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {previewData.map((row, rIdx) => (
                  <tr key={rIdx} style={{ borderBottom: '1px solid rgba(255,255,255,0.02)' }}>
                    {previewCols.map((c, cIdx) => (
                      <td key={cIdx} style={{ padding: '10px 12px', whiteSpace: 'nowrap', maxWidth: '200px', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                        {String(row[c])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

    </div>
  );
}
