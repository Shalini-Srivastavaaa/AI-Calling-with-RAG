import React, { useState, useEffect } from 'react';
import { BrowserRouter as Router, Routes, Route, NavLink, Navigate } from 'react-router-dom';
import { useTable } from 'react-table';
import { Pie } from 'react-chartjs-2';
import {
  Chart as ChartJS,
  Tooltip,
  Legend,
  ArcElement
} from 'chart.js';
import { formatSummary } from './analysis';
import './App.css';

ChartJS.register(
  Tooltip,
  Legend,
  ArcElement
);


const languages = [
  { code: 'bn-IN', name: 'Bengali (India)' },
  { code: 'en-IN', name: 'English (India)' },
  { code: 'en-US', name: 'English (United States)' },
  { code: 'gu-IN', name: 'Gujarati (India)' },
  { code: 'hi-IN', name: 'Hindi (India)' },
  { code: 'kn-IN', name: 'Kannada (India)' },
  { code: 'ml-IN', name: 'Malayalam (India)' },
  { code: 'mr-IN', name: 'Marathi (India)' },
  { code: 'ta-IN', name: 'Tamil (India)' },
  { code: 'te-IN', name: 'Telugu (India)' },
  { code: 'ur-IN', name: 'Urdu (India)' }
];

const voices = [
  { value: 'Puck', label: 'Puck (Male)' },
  { value: 'Charon', label: 'Charon (Male)' },
  { value: 'Kore', label: 'Kore (Female)' },
  { value: 'Fenrir', label: 'Fenrir (Male)' },
  { value: 'Aoede', label: 'Aoede (Female)' },
  { value: 'Leda', label: 'Leda (Female)' },
  { value: 'Orus', label: 'Orus (Male)' },
  { value: 'Zephyr', label: 'Zephyr (Female)' }
];

// Title card at the top of every page, with the page's main action on the right
function PageHeader({ title, subtitle, children }) {
  return (
    <header className="card hero">
      <div>
        <h2>{title}</h2>
        <p>{subtitle}</p>
      </div>
      {children}
    </header>
  );
}

// OutboundAssistantsPage - List, create, edit, delete, dispatch
function OutboundAssistantsPage() {
  const [assistants, setAssistants] = useState([]);
  const [loading, setLoading] = useState(true);
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [showEditModal, setShowEditModal] = useState(false);
  const [editAssistant, setEditAssistant] = useState(null);
  const [phoneNumber, setPhoneNumber] = useState('');
  const [selectedAssistantId, setSelectedAssistantId] = useState(null);
  const [status, setStatus] = useState('');
  const [provider, setProvider] = useState('vobiz');
  const [callerId, setCallerId] = useState('');
  const [createSilenceTimeout, setCreateSilenceTimeout] = useState(30);
  const [editSilenceTimeout, setEditSilenceTimeout] = useState(30);
  const [createRepromptInterval, setCreateRepromptInterval] = useState(3);
  const [editRepromptInterval, setEditRepromptInterval] = useState(3);
  const [createRepromptPhrase, setCreateRepromptPhrase] = useState('');
  const [editRepromptPhrase, setEditRepromptPhrase] = useState('');
  const fetchAssistants = () => {
    setLoading(true);
    fetch('/api/assistants')
      .then(res => res.json())
      .then(data => {
        const outbound = data.filter(a => a.type === 'outbound');
        setAssistants(outbound);
        setLoading(false);
      })
      .catch(err => {
        console.error(err);
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchAssistants();
  }, []);

  const handleCreate = async (e) => {
    e.preventDefault();
    const formData = new FormData(e.target);
    const data = {
      name: formData.get('name'),
      type: 'outbound',
      system_prompt: formData.get('system_prompt'),
      voice: formData.get('voice'),
      language: formData.get('language'),
      summary_prompt: formData.get('summary_prompt') || null,
      first_message: formData.get('first_message') || "",
      silence_timeout: parseInt(formData.get('silence_timeout')) || 30,
      re_prompt_interval: parseInt(formData.get('re_prompt_interval')) || 3,
      re_prompt_phrase: formData.get('re_prompt_phrase') || ""
    };

    try {
      const response = await fetch('/api/assistants', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data)
      });
      if (response.ok) {
        setShowCreateModal(false);
        fetchAssistants();
      }
    } catch (error) {
      console.error(error);
    }
  };

  const handleUpdate = async (e) => {
    e.preventDefault();
    const formData = new FormData(e.target);
    const data = {
      name: formData.get('name'),
      system_prompt: formData.get('system_prompt'),
      voice: formData.get('voice'),
      language: formData.get('language'),
      summary_prompt: formData.get('summary_prompt') || null,
      first_message: formData.get('first_message') || "",
      silence_timeout: parseInt(formData.get('silence_timeout')) || 30,
      re_prompt_interval: parseInt(formData.get('re_prompt_interval')) || 3,
      re_prompt_phrase: formData.get('re_prompt_phrase') || ""
    };

    try {
      const response = await fetch(`/api/assistants/${editAssistant.id}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data)
      });
      if (response.ok) {
        setShowEditModal(false);
        fetchAssistants();
      }
    } catch (error) {
      console.error(error);
    }
  };

  const handleDelete = async (id) => {
    if (window.confirm('Delete this assistant?')) {
      try {
        const response = await fetch(`/api/assistants/${id}`, { method: 'DELETE' });
        if (response.ok) {
          fetchAssistants();
        }
      } catch (error) {
        console.error(error);
      }
    }
  };

  const handleDispatch = async () => {
    if (!selectedAssistantId || !phoneNumber) return;
    try {
      const response = await fetch('/dispatch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ assistant_id: selectedAssistantId, phone_number: phoneNumber, provider, caller_id: callerId })
      });
      const data = await response.json();
      if (response.ok) {
        setStatus('Call dispatched successfully!');
      } else {
        setStatus(`Error: ${data.error}`);
      }
    } catch (error) {
      setStatus(`Request failed: ${error.message}`);
    }
  };

  useEffect(() => {
    setEditSilenceTimeout(editAssistant?.silence_timeout || 30);
    setEditRepromptInterval(editAssistant?.re_prompt_interval || 3);
    setEditRepromptPhrase(editAssistant?.re_prompt_phrase || '');
  }, [editAssistant]);

  return (
    <div className="page-content">
      <PageHeader title="Outbound Assistants" subtitle="Pick an assistant, enter a number and the agent places the call.">
        <button onClick={() => setShowCreateModal(true)} className="dispatch-button">Create New Assistant</button>
      </PageHeader>
      {loading ? <p>Loading...</p> : (
        <ul className="assistant-list">
          {assistants.map(a => (
            <li key={a.id} className={a.id === selectedAssistantId ? 'selected' : ''}>
              <span className="item-title">
                {a.name}
                <span className="item-meta">{a.language} · {a.voice} voice</span>
              </span>
              <button onClick={() => { setSelectedAssistantId(a.id); }}>Select for Dispatch</button>
              <button className="secondary" onClick={() => { setEditAssistant(a); setShowEditModal(true); }}>Edit</button>
              <button className="danger" onClick={() => handleDelete(a.id)}>Delete</button>
            </li>
          ))}
        </ul>
      )}
      {selectedAssistantId && (
        <section className="card">
          <h3>Place a call</h3>
          <div className="form-row">
            <div className="form-group">
              <label>Phone Number:</label>
              <input type="text" value={phoneNumber} onChange={e => setPhoneNumber(e.target.value)} placeholder="+91XXXXXXXXXX" />
            </div>
            <div className="form-group">
              <label>Provider:</label>
              <select value={provider} onChange={e => setProvider(e.target.value)}>
                <option value="vobiz">Vobiz</option>
                <option value="twilio">Twilio</option>
                <option value="pulse">Pulse</option>
                <option value="exotel">Exotel</option>
              </select>
            </div>
            <div className="form-group">
              <label>Caller ID (optional):</label>
              <input
                type="text"
                value={callerId}
                onChange={e => setCallerId(e.target.value)}
                placeholder="empty = trunk's number"
              />
              <small>Required for Twilio only.</small>
            </div>
          </div>
          <button onClick={handleDispatch} className="dispatch-button">Dispatch Call</button>
          <p className="status">{status}</p>
        </section>
      )}

      {showCreateModal && (
        <div className="modal">
          <div className="modal-content">
            <h2>Create Outbound Assistant</h2>
            <form onSubmit={handleCreate} className="call-form">
              <div className="form-group">
                <label>Name:</label>
                <input type="text" name="name" required />
              </div>
              <div className="form-group">
                <label>System Prompt:</label>
                <textarea name="system_prompt" rows={4} required />
              </div>
              <div className="form-group">
                <label>Summary Prompt (optional):</label>
                <textarea name="summary_prompt" rows={4} />
              </div>
              <div className="form-group">
                <label>
                  First Message (Spoken Immediately on Call Connect) <span className="required">*</span>
                </label>
                <textarea
                  name="first_message"
                  rows={3}
                  required
                  placeholder="नमस्ते! मैं आपकी कैसे मदद कर सकता हूँ?"

                />
                <small>
                  Spoken as soon as the call connects.
                </small>
              </div>
              <div className="form-group">
                <label>Re-prompt Phrase (spoken after silence):</label>
                <textarea
                  name="re_prompt_phrase"
                  rows={2}
                  value={createRepromptPhrase}
                  onChange={e => setCreateRepromptPhrase(e.target.value)}
                  placeholder="Are you still there? (Leave blank for language default)"

                />
                <small>
                  This will be spoken after {createRepromptInterval}s of user silence. If blank, uses language-specific default.
                </small>
              </div>
              <div className="form-group">
                <label>Language:</label>
                <select name="language" defaultValue="en-IN">
                  {languages.map(lang => <option key={lang.code} value={lang.code}>{lang.name}</option>)}
                </select>
              </div>
              <div className="form-group">
                <label>Voice:</label>
                <select name="voice">
                  {voices.map(v => <option key={v.value} value={v.value}>{v.label}</option>)}
                </select>
              </div>
              <div className="form-group slider-group">
                <label>Silence Timeout (seconds):</label>
                <div className="slider-container">
                  <input
                    type="range"
                    name="silence_timeout"
                    min="5"
                    max="60"
                    value={createSilenceTimeout}
                    onChange={e => setCreateSilenceTimeout(parseInt(e.target.value))}
                  />
                  <div className="value-box">{createSilenceTimeout}</div>
                </div>
                <small>Call ends if user is silent for this long after agent speaks (5-60s).</small>
              </div>
              <div className="form-group slider-group">
                <label>Re-prompt Interval (seconds):</label>
                <div className="slider-container">
                  <input
                    type="range"
                    name="re_prompt_interval"
                    min="2"
                    max="15"
                    value={createRepromptInterval}
                    onChange={e => setCreateRepromptInterval(parseInt(e.target.value))}
                  />
                  <div className="value-box">{createRepromptInterval}</div>
                </div>
                <small>Time to wait before asking user to repeat if no speech detected (2-15s).</small>
              </div>
              <div className="form-actions">
                <button type="submit" className="dispatch-button">Save</button>
                <button type="button" className="secondary" onClick={() => setShowCreateModal(false)}>Cancel</button>
              </div>
            </form>
          </div>
        </div>
      )}

      {showEditModal && editAssistant && (
        <div className="modal">
          <div className="modal-content">
            <h2>Edit Outbound Assistant</h2>
            <form onSubmit={handleUpdate} className="call-form">
              <div className="form-group">
                <label>Name:</label>
                <input type="text" name="name" defaultValue={editAssistant.name} required />
              </div>
              <div className="form-group">
                <label>System Prompt:</label>
                <textarea name="system_prompt" rows={4} defaultValue={editAssistant.system_prompt} required />
              </div>
              <div className="form-group">
                <label>Summary Prompt (optional):</label>
                <textarea name="summary_prompt" rows={4} defaultValue={editAssistant.summary_prompt || ''} />
              </div>
              <div className="form-group">
                <label>
                  First Message (Spoken Immediately on Call Connect) <span className="required">*</span>
                </label>
                <textarea
                  name="first_message"
                  rows={3}
                  required
                  defaultValue={editAssistant?.first_message || ''}
                  placeholder="नमस्ते! मैं आपकी कैसे मदद कर सकता हूँ?"

                />
                <small>
                  Spoken as soon as the call connects.
                </small>
              </div>
              <div className="form-group">
                <label>Re-prompt Phrase (spoken after silence):</label>
                <textarea
                  name="re_prompt_phrase"
                  rows={2}
                  value={editRepromptPhrase}
                  onChange={e => setEditRepromptPhrase(e.target.value)}
                  placeholder=" Are you still there? (Leave blank for language default)"

                />
                <small>
                  This will be spoken after {editRepromptInterval}s of user silence. If blank, uses language-specific default.
                </small>
              </div>
              <div className="form-group">
                <label>Language:</label>
                <select name="language" defaultValue={editAssistant.language}>
                  {languages.map(lang => <option key={lang.code} value={lang.code}>{lang.name}</option>)}
                </select>
              </div>
              <div className="form-group">
                <label>Voice:</label>
                <select name="voice" defaultValue={editAssistant.voice}>
                  {voices.map(v => <option key={v.value} value={v.value}>{v.label}</option>)}
                </select>
              </div>
              <div className="form-group slider-group">
                <label>Silence Timeout (seconds):</label>
                <div className="slider-container">
                  <input
                    type="range"
                    name="silence_timeout"
                    min="5"
                    max="60"
                    value={editSilenceTimeout}
                    onChange={e => setEditSilenceTimeout(parseInt(e.target.value))}
                  />
                  <div className="value-box">{editSilenceTimeout}</div>
                </div>
                <small>Call ends if user is silent for this long after agent speaks (5-60s).</small>
              </div>
              <div className="form-group slider-group">
                <label>Re-prompt Interval (seconds):</label>
                <div className="slider-container">
                  <input
                    type="range"
                    name="re_prompt_interval"
                    min="2"
                    max="15"
                    value={editRepromptInterval}
                    onChange={e => setEditRepromptInterval(parseInt(e.target.value))}
                  />
                  <div className="value-box">{editRepromptInterval}</div>
                </div>
                <small>Time to wait before asking user to repeat if no speech detected (2-15s).</small>
              </div>
              <div className="form-actions">
                <button type="submit" className="dispatch-button">Update</button>
                <button type="button" className="secondary" onClick={() => setShowEditModal(false)}>Cancel</button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}

// InboundAssistantsPage - list, create, edit, delete, assign a phone number
function InboundAssistantsPage() {
  const [assistants, setAssistants] = useState([]);
  const [loading, setLoading] = useState(true);
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [showEditModal, setShowEditModal] = useState(false);
  const [editAssistant, setEditAssistant] = useState(null);
  const [phoneNumber, setPhoneNumber] = useState('');
  const [selectedAssistantId, setSelectedAssistantId] = useState(null);
  const [createSilenceTimeout, setCreateSilenceTimeout] = useState(30);
  const [editSilenceTimeout, setEditSilenceTimeout] = useState(30);
  const [createRepromptInterval, setCreateRepromptInterval] = useState(3);
  const [editRepromptInterval, setEditRepromptInterval] = useState(3);
  const [createRepromptPhrase, setCreateRepromptPhrase] = useState('');
  const [editRepromptPhrase, setEditRepromptPhrase] = useState('');

  const fetchAssistants = () => {
    setLoading(true);
    fetch('/api/assistants')
      .then(res => res.json())
      .then(data => {
        const inbound = data.filter(a => a.type === 'inbound');
        setAssistants(inbound);
        setLoading(false);
      })
      .catch(err => {
        console.error(err);
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchAssistants();
  }, []);

  const handleCreate = async (e) => {
    e.preventDefault();
    const formData = new FormData(e.target);
    const data = {
      name: formData.get('name'),
      type: 'inbound',
      system_prompt: formData.get('system_prompt'),
      voice: formData.get('voice'),
      language: formData.get('language'),
      summary_prompt: formData.get('summary_prompt') || null,
      first_message: formData.get('first_message') || "",
      silence_timeout: parseInt(formData.get('silence_timeout')) || 30,
      re_prompt_interval: parseInt(formData.get('re_prompt_interval')) || 3,
      re_prompt_phrase: formData.get('re_prompt_phrase') || ""
    };

    try {
      const response = await fetch('/api/assistants', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data)
      });
      if (response.ok) {
        setShowCreateModal(false);
        fetchAssistants();
      }
    } catch (error) {
      console.error(error);
    }
  };

  const handleUpdate = async (e) => {
    e.preventDefault();
    const formData = new FormData(e.target);
    const data = {
      name: formData.get('name'),
      system_prompt: formData.get('system_prompt'),
      voice: formData.get('voice'),
      language: formData.get('language'),
      summary_prompt: formData.get('summary_prompt') || null,
      first_message: formData.get('first_message') || "",
      silence_timeout: parseInt(formData.get('silence_timeout')) || 30,
      re_prompt_interval: parseInt(formData.get('re_prompt_interval')) || 3,
      re_prompt_phrase: formData.get('re_prompt_phrase') || ""
    };

    try {
      const response = await fetch(`/api/assistants/${editAssistant.id}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data)
      });
      if (response.ok) {
        setShowEditModal(false);
        fetchAssistants();
      }
    } catch (error) {
      console.error(error);
    }
  };

  const handleDelete = async (id) => {
    if (window.confirm('Delete this assistant?')) {
      try {
        const response = await fetch(`/api/assistants/${id}`, { method: 'DELETE' });
        if (response.ok) {
          fetchAssistants();
        }
      } catch (error) {
        console.error(error);
      }
    }
  };

  const handleAssign = async () => {
    if (!selectedAssistantId || !phoneNumber) return;
    try {
      const response = await fetch('/api/assign_inbound', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ assistant_id: selectedAssistantId, phone_number: phoneNumber })      });
      const data = await response.json();
      alert(response.ok ? 'Assigned successfully' : `Error: ${data.error}`);
    } catch (error) {
      console.error(error);
      alert('Assignment failed');
    }
  };
  useEffect(() => {
    setEditSilenceTimeout(editAssistant?.silence_timeout || 30);
    setEditRepromptInterval(editAssistant?.re_prompt_interval || 3);
    setEditRepromptPhrase(editAssistant?.re_prompt_phrase || '');
  }, [editAssistant]);
  return (
    <div className="page-content">
      <PageHeader title="Inbound Assistants" subtitle="Choose which assistant answers calls to a phone number.">
        <button onClick={() => setShowCreateModal(true)} className="dispatch-button">Create New Assistant</button>
      </PageHeader>
      {loading ? <p>Loading...</p> : (
        <ul className="assistant-list">
          {assistants.map(a => (
            <li key={a.id} className={a.id === selectedAssistantId ? 'selected' : ''}>
              <span className="item-title">
                {a.name}
                <span className="item-meta">{a.language} · {a.voice} voice</span>
              </span>
              <button onClick={() => { setSelectedAssistantId(a.id); }}>Select for Assignment</button>
              <button className="secondary" onClick={() => { setEditAssistant(a); setShowEditModal(true); }}>Edit</button>
              <button className="danger" onClick={() => handleDelete(a.id)}>Delete</button>
            </li>
          ))}
        </ul>
      )}
      {selectedAssistantId && (
        <section className="card">
          <h3>Assign a phone number</h3>
          <div className="form-group">
            <label>Phone Number to Assign:</label>
            <input type="text" value={phoneNumber} onChange={e => setPhoneNumber(e.target.value)} placeholder="+91XXXXXXXXXX" />
          </div>
          <button onClick={handleAssign} className="dispatch-button">Assign to Phone</button>
        </section>
      )}

      {showCreateModal && (
        <div className="modal">
          <div className="modal-content">
            <h2>Create Inbound Assistant</h2>
            <form onSubmit={handleCreate} className="call-form">
              <div className="form-group">
                <label>Name:</label>
                <input type="text" name="name" required />
              </div>
              <div className="form-group">
                <label>System Prompt:</label>
                <textarea name="system_prompt" rows={4} required />
              </div>
              <div className="form-group">
                <label>
                  First Message (Spoken Immediately)<span className="required">*</span>
                </label>
                <textarea
                  name="first_message"
                  rows={3}
                  required
                  placeholder="नमस्ते! मैं ABC कंपनी से बोल रहा हूँ। "

                />
                <small>
                  Spoken as soon as the call connects.
                </small>
              </div>
              <div className="form-group">
                <label>Re-prompt Phrase (spoken after silence):</label>
                <textarea
                  name="re_prompt_phrase"
                  rows={2}
                  value={createRepromptPhrase}
                  onChange={e => setCreateRepromptPhrase(e.target.value)}
                  placeholder=" Are you still there? (Leave blank for language default)"

                />
                <small>
                  This will be spoken after {createRepromptInterval}s of user silence. If blank, uses language-specific default.
                </small>
              </div>
              <div className="form-group">
                <label>Summary Prompt (optional):</label>
                <textarea name="summary_prompt" rows={4} />
              </div>
              <div className="form-group">
                <label>Language:</label>
                <select name="language" defaultValue="en-IN">
                  {languages.map(lang => <option key={lang.code} value={lang.code}>{lang.name}</option>)}
                </select>
              </div>
              <div className="form-group">
                <label>Voice:</label>
                <select name="voice">
                  {voices.map(v => <option key={v.value} value={v.value}>{v.label}</option>)}
                </select>
              </div>
              <div className="form-group slider-group">
                <label>Silence Timeout (seconds):</label>
                <div className="slider-container">
                  <input
                    type="range"
                    name="silence_timeout"
                    min="5"
                    max="60"
                    value={createSilenceTimeout}
                    onChange={e => setCreateSilenceTimeout(parseInt(e.target.value))}
                  />
                  <div className="value-box">{createSilenceTimeout}</div>
                </div>
                <small>Call ends if user is silent for this long after agent speaks (5-60s).</small>
              </div>
              <div className="form-group slider-group">
                <label>Re-prompt Interval (seconds):</label>
                <div className="slider-container">
                  <input
                    type="range"
                    name="re_prompt_interval"
                    min="2"
                    max="15"
                    value={createRepromptInterval}
                    onChange={e => setCreateRepromptInterval(parseInt(e.target.value))}
                  />
                  <div className="value-box">{createRepromptInterval}</div>
                </div>
                <small>Time to wait before asking user to repeat if no speech detected (2-15s).</small>
              </div>
              <div className="form-actions">
                <button type="submit" className="dispatch-button">Save</button>
                <button type="button" className="secondary" onClick={() => setShowCreateModal(false)}>Cancel</button>
              </div>
            </form>
          </div>
        </div>
      )}

      {showEditModal && editAssistant && (
        <div className="modal">
          <div className="modal-content">
            <h2>Edit Inbound Assistant</h2>
            <form onSubmit={handleUpdate} className="call-form">
              <div className="form-group">
                <label>Name:</label>
                <input type="text" name="name" defaultValue={editAssistant.name} required />
              </div>
              <div className="form-group">
                <label>System Prompt:</label>
                <textarea name="system_prompt" rows={4} defaultValue={editAssistant.system_prompt} required />
              </div>
              <div className="form-group">
                <label>Summary Prompt (optional):</label>
                <textarea name="summary_prompt" rows={4} defaultValue={editAssistant.summary_prompt || ''} />
              </div>
              <div className="form-group">
                <label>
                  First Message (Spoken Immediately)<span className="required">*</span>
                </label>
                <textarea
                  name="first_message"
                  rows={3}
                  required
                  defaultValue={editAssistant?.first_message || ''}
                  placeholder="नमस्ते! मैं ABC कंपनी से बोल रहा हूँ। "

                />
                <small>
                  Spoken as soon as the call connects.
                </small>
              </div>
              <div className="form-group">
                <label>Re-prompt Phrase (spoken after silence):</label>
                <textarea
                  name="re_prompt_phrase"
                  rows={2}
                  value={editRepromptPhrase}
                  onChange={e => setEditRepromptPhrase(e.target.value)}
                  placeholder=" Are you still there? (Leave blank for language default)"

                />
                <small>
                  This will be spoken after {editRepromptInterval}s of user silence. If blank, uses language-specific default.
                </small>
              </div>
              <div className="form-group">
                <label>Language:</label>
                <select name="language" defaultValue={editAssistant.language}>
                  {languages.map(lang => <option key={lang.code} value={lang.code}>{lang.name}</option>)}
                </select>
              </div>
              <div className="form-group">
                <label>Voice:</label>
                <select name="voice" defaultValue={editAssistant.voice}>
                  {voices.map(v => <option key={v.value} value={v.value}>{v.label}</option>)}
                </select>
              </div>
              <div className="form-group slider-group">
                <label>Silence Timeout (seconds):</label>
                <div className="slider-container">
                  <input
                    type="range"
                    name="silence_timeout"
                    min="5"
                    max="60"
                    value={editSilenceTimeout}
                    onChange={e => setEditSilenceTimeout(parseInt(e.target.value))}
                  />
                  <div className="value-box">{editSilenceTimeout}</div>
                </div>
                <small>Call ends if user is silent for this long after agent speaks (5-60s).</small>
             </div>
              <div className="form-group slider-group">
                <label>Re-prompt Interval (seconds):</label>
                <div className="slider-container">
                  <input
                    type="range"
                    name="re_prompt_interval"
                    min="2"
                    max="15"
                    value={editRepromptInterval}
                    onChange={e => setEditRepromptInterval(parseInt(e.target.value))}
                  />
                  <div className="value-box">{editRepromptInterval}</div>
                </div>
                <small>Time to wait before asking user to repeat if no speech detected (2-15s).</small>
              </div>
              <div className="form-actions">
                <button type="submit" className="dispatch-button">Update</button>
                <button type="button" className="secondary" onClick={() => setShowEditModal(false)}>Cancel</button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}

// CallTablePage
function CallTablePage() {
  const [calls, setCalls] = useState([]);
  const [loading, setLoading] = useState(true);
  const [showModal, setShowModal] = useState(false);
  const [modalTitle, setModalTitle] = useState('');
  const [modalContent, setModalContent] = useState('');

  const openModal = (title, content) => {
    setModalTitle(title);
    setModalContent(content || 'No content available');
    setShowModal(true);
  };
  const fetchCalls = () => {
    setLoading(true);
    fetch('/api/calls')
      .then(res => res.json())
      .then(data => {
        setCalls(data);
        setLoading(false);
      })
      .catch(err => {
        console.error(err);
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchCalls();
  }, []);

  const columns = React.useMemo(() => [
      { Header: 'Phone', accessor: 'phone_number' },
      { Header: 'Started', accessor: 'start_time', Cell: ({ value }) => new Date(value).toLocaleString() },
      { Header: 'Duration', accessor: 'duration', Cell: ({ value }) => `${value}s` },
      {
        Header: 'Answered',
        accessor: 'answered',
        Cell: ({ value }) => <span className={`badge ${value ? 'ok' : 'bad'}`}>{value ? 'Yes' : 'No'}</span>
      },
      {
        Header: 'Transcript',
        accessor: 'transcript',
        Cell: ({ value }) => <button className="secondary" onClick={() => openModal('Transcript', value)}>View</button>
      },
      {
        Header: 'Summary',
        accessor: 'summary',
        Cell: ({ row }) => <button className="secondary" onClick={() => openModal('Summary', formatSummary(row.original.summary, row.original.analysis))}>View</button>
      },
      {
        Header: 'Recording',
        accessor: 'has_recording',
        Cell: ({ row }) => row.original.has_recording
          ? <audio controls preload="none" src={`/api/calls/${row.original.id}/recording`} />
          : '-'
      },
      { Header: 'Language', accessor: 'language' }
    ], []);

  const { getTableProps, getTableBodyProps, headerGroups, rows, prepareRow } = useTable({ columns, data: calls });

  return (
    <div className="page-content">
      <PageHeader title="Calls" subtitle="Every call with its transcript, summary and recording.">
        <button onClick={fetchCalls} className="dispatch-button">Refresh</button>
      </PageHeader>
      {loading ? (
        <p>Loading calls...</p>
      ) : (
        <div className="card table-wrap">
        <table {...getTableProps()} className="analytics-table">
          <thead>
            {headerGroups.map(headerGroup => (
              <tr {...headerGroup.getHeaderGroupProps()}>
                {headerGroup.headers.map(column => (
                  <th {...column.getHeaderProps()}>{column.render('Header')}</th>
                ))}
              </tr>
            ))}
          </thead>
          <tbody {...getTableBodyProps()}>
            {rows.map(row => {
              prepareRow(row);
              return (
                <tr {...row.getRowProps()}>
                  {row.cells.map(cell => (
                    <td {...cell.getCellProps()}>{cell.render('Cell')}</td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
        </div>
      )}
      {showModal && (
        <div className="modal">
          <div className="modal-content">
            <h2>{modalTitle}</h2>
            <pre>{modalContent}</pre>
            <button onClick={() => setShowModal(false)}>Close</button>
          </div>
        </div>
      )}
    </div>
  );
}

// KnowledgePage - upload documents the agent can search during calls (RAG)
const MAX_UPLOAD_MB = 50; // keep in sync with MAX_UPLOAD_MB on the backend

function KnowledgePage() {
  const [docs, setDocs] = useState([]);
  const [assistants, setAssistants] = useState([]);
  const [assistantId, setAssistantId] = useState('');
  const [files, setFiles] = useState([]);
  const [messages, setMessages] = useState([]);
  const [uploading, setUploading] = useState(false);

  const fetchDocs = () => {
    fetch('/api/knowledge').then(res => res.json()).then(setDocs).catch(console.error);
  };

  useEffect(() => {
    fetchDocs();
    fetch('/api/assistants').then(res => res.json()).then(setAssistants).catch(console.error);
  }, []);

  // Large files are indexed in the background, so poll while anything is still processing
  const anyProcessing = docs.some(d => d.status === 'processing');
  useEffect(() => {
    if (!anyProcessing) return undefined;
    const timer = setInterval(fetchDocs, 2000);
    return () => clearInterval(timer);
  }, [anyProcessing]);

  const handleUpload = async (e) => {
    e.preventDefault();
    const form = e.target;
    setUploading(true);
    const results = [];
    for (const file of files) {
      if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
        results.push(`${file.name}: too large (max ${MAX_UPLOAD_MB} MB)`);
        continue;
      }
      const body = new FormData();
      body.append('file', file);
      if (assistantId) body.append('assistant_id', assistantId);
      try {
        const response = await fetch('/api/knowledge', { method: 'POST', body });
        if (response.ok) {
          results.push(`${file.name}: uploaded, indexing in the background`);
        } else {
          let detail = `HTTP ${response.status}`;
          try { detail = (await response.json()).error || detail; } catch (err) { /* not JSON */ }
          results.push(`${file.name}: ${detail}`);
        }
      } catch (error) {
        results.push(`${file.name}: request failed (${error.message})`);
      }
    }
    setMessages(results);
    setFiles([]);
    form.reset();
    setUploading(false);
    fetchDocs();
  };

  const handleDelete = async (doc) => {
    if (doc.status !== 'failed' && !window.confirm('Delete this document?')) return;
    await fetch(`/api/knowledge/${doc.doc_id}`, { method: 'DELETE' });
    fetchDocs();
  };

  const assistantName = (id) => {
    if (id === null || id === undefined) return 'All assistants';
    const a = assistants.find(x => x.id === id);
    return a ? a.name : `Assistant #${id}`;
  };

  const progressText = (d) => {
    if (d.stage === 'embedding' && d.total > 0) {
      return `Embedding ${d.done.toLocaleString()} / ${d.total.toLocaleString()} chunks (${Math.round(100 * d.done / d.total)}%)`;
    }
    return d.stage === 'extracting' ? 'Reading file...' : 'Queued...';
  };

  return (
    <div className="page-content">
      <PageHeader
        title="Knowledge Base"
        subtitle="The agent searches these documents during a call to answer factual questions. A document is searchable once it shows as ready."
      />
      <form onSubmit={handleUpload} className="card call-form">
        <h3>Upload documents</h3>
        <div className="form-row">
        <div className="form-group">
          <label>Documents:</label>
          <input type="file" multiple accept=".pdf,.txt,.md" onChange={e => setFiles(Array.from(e.target.files))} />
          <small>PDF, TXT or MD, up to {MAX_UPLOAD_MB} MB each. Big files are indexed in the background.</small>
        </div>
        <div className="form-group">
          <label>Available to:</label>
          <select value={assistantId} onChange={e => setAssistantId(e.target.value)}>
            <option value="">All assistants</option>
            {assistants.map(a => <option key={a.id} value={a.id}>{a.name} ({a.type})</option>)}
          </select>
        </div>
        </div>
        <div className="form-actions">
          <button type="submit" className="dispatch-button" disabled={files.length === 0 || uploading}>
            {uploading ? 'Uploading...' : `Upload${files.length > 1 ? ` ${files.length} files` : ''}`}
          </button>
        </div>
        {messages.map((m, i) => <p key={i} className="status">{m}</p>)}
      </form>
      <ul className="assistant-list">
        {docs.map(d => (
          <li key={d.doc_id}>
            <span className="item-title">
              {d.filename}
              <span className="item-meta">
                {assistantName(d.assistant_id)}
                {d.status === 'ready' && ` · ${d.chunks.toLocaleString()} chunks`}
              </span>
            </span>
            {d.status === 'ready' && <span className="badge ok">ready</span>}
            {d.status === 'failed' && <span className="badge bad">failed: {d.error}</span>}
            {d.status === 'processing' && (
              <span className="progress-wrap">
                <span className="progress-bar">
                  <span className="progress-fill"
                        style={{ width: `${d.total > 0 ? Math.round(100 * d.done / d.total) : 3}%` }} />
                </span>
                <small>{progressText(d)}</small>
              </span>
            )}
            {d.status !== 'processing' && (
              <button className="danger" onClick={() => handleDelete(d)}>{d.status === 'failed' ? 'Dismiss' : 'Delete'}</button>
            )}
          </li>
        ))}
        {docs.length === 0 && <li>No documents yet.</li>}
      </ul>
    </div>
  );
}

// AnalyticsPage - headline numbers and charts
function AnalyticsPage() {
  const [stats, setStats] = useState({ total_calls: 0, avg_duration: 0, calls_by_lang: {} });
  const [calls, setCalls] = useState([]);

  useEffect(() => {
    fetch('/api/stats').then(res => res.json()).then(setStats).catch(console.error);
    fetch('/api/calls').then(res => res.json()).then(setCalls).catch(console.error);
  }, []);

  const answered = calls.filter(c => c.answered).length;
  const languageCodes = Object.keys(stats.calls_by_lang || {});

  const metrics = [
    { label: 'Total calls', value: stats.total_calls },
    { label: 'Answered', value: answered },
    { label: 'Average duration', value: `${Math.round(Number(stats.avg_duration) || 0)}s` }
  ];

  const languageData = {
    labels: languageCodes,
    datasets: [{
      data: Object.values(stats.calls_by_lang || {}),
      backgroundColor: ['#2563eb', '#93c5fd', '#0f1b33', '#38bdf8', '#6366f1', '#14b8a6', '#f59e0b', '#ef4444', '#8b5cf6', '#64748b']
    }]
  };

  return (
    <div className="page-content">
      <PageHeader title="Analytics" subtitle="How the calls are going: volume, answers, duration and languages." />
      <div className="metrics">
        {metrics.map(m => (
          <div key={m.label} className="card metric">
            <div className="metric-label">{m.label}</div>
            <div className="metric-value">{m.value}</div>
          </div>
        ))}
      </div>
      <div className="chart-grid">
        <section className="card">
          <h3>Calls by language</h3>
          {languageCodes.length === 0 ? <p className="hint">No calls yet.</p> : (
            <div className="chart-box">
              <Pie data={languageData} options={{ maintainAspectRatio: false }} />
            </div>
          )}
        </section>
      </div>
    </div>
  );
}

function App() {
  return (
    <Router>
      <div className="dashboard">
        <header className="dashboard-header">
          <div className="header-inner">
            <h1>AI Calling with RAG</h1>
            <nav className="top-nav">
              <NavLink to="/outbound">Outbound</NavLink>
              <NavLink to="/inbound">Inbound</NavLink>
              <NavLink to="/knowledge">Knowledge Base</NavLink>
              <NavLink to="/calls">Calls</NavLink>
              <NavLink to="/analytics">Analytics</NavLink>
            </nav>
          </div>
        </header>
        <main className="dashboard-main">
          <Routes>
            <Route path="/outbound" element={<OutboundAssistantsPage />} />
            <Route path="/inbound" element={<InboundAssistantsPage />} />
            <Route path="/knowledge" element={<KnowledgePage />} />
            <Route path="/calls" element={<CallTablePage />} />
            <Route path="/analytics" element={<AnalyticsPage />} />
            {/* Default route */}
            <Route path="*" element={<Navigate to="/outbound" replace />} />
          </Routes>
        </main>
      </div>
    </Router>
  );
}

export default App;
