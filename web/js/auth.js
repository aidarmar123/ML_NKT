/** Authentication, role-based UI visibility, and admin user management. */

import { apiFetch, getToken, setToken } from './api.js';

const $ = id => document.getElementById(id);

export const ROLE_LABELS = {
  admin: 'Администратор',
  engineer: 'Инженер-технолог',
  director: 'Руководитель',
};

let currentUser = null;

export function getCurrentUser() {
  return currentUser;
}

export function applyRolePermissions(user) {
  currentUser = user;
  const role = user.role;

  $('currentUserName').textContent = user.display_name;
  $('currentUserRole').textContent = ROLE_LABELS[role] || role;

  document.querySelectorAll('[data-roles]').forEach(el => {
    const allowed = el.dataset.roles.split(',').map(s => s.trim());
    el.hidden = !allowed.includes(role);
  });
}

export async function restoreSession() {
  if (!getToken()) return null;
  try {
    const data = await apiFetch('/api/auth/me');
    return data.user || null;
  } catch {
    setToken('');
    return null;
  }
}

export async function login(username, password) {
  const data = await apiFetch('/api/auth/login', {
    method: 'POST',
    json: { username, password },
  });
  setToken(data.token);
  return data.user;
}

export async function logout() {
  try {
    await apiFetch('/api/auth/logout', { method: 'POST' });
  } catch {
    // ignore
  }
  setToken('');
  currentUser = null;
}

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#039;',
  }[ch]));
}

export async function loadUsersTable() {
  if (!currentUser || currentUser.role !== 'admin') return;
  const tbody = $('usersTableBody');
  try {
    const data = await apiFetch('/api/users');
    const users = data.users || [];
    tbody.innerHTML = users.map(u => {
      const isSelf = u.id === currentUser.id;
      return `
        <tr>
          <td class="mono">${escapeHtml(u.username)}</td>
          <td>${escapeHtml(u.display_name)}</td>
          <td><span class="badge">${escapeHtml(ROLE_LABELS[u.role] || u.role)}</span></td>
          <td style="text-align:right">
            ${isSelf
              ? '<span style="font-size:11px;color:var(--text-muted)">Вы</span>'
              : `<button class="btn btn-sm btn-danger-ghost" data-del-user="${u.id}">Удалить</button>`}
          </td>
        </tr>
      `;
    }).join('');
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">${escapeHtml(err.message)}</td></tr>`;
  }
}

export function initUsersAdminHandlers() {
  $('createUserForm').addEventListener('submit', async e => {
    e.preventDefault();
    const fb = $('userFormFeedback');
    fb.textContent = 'Создание...';
    try {
      await apiFetch('/api/users', {
        method: 'POST',
        json: {
          username: $('newUsername').value.trim(),
          display_name: $('newDisplayName').value.trim(),
          role: $('newUserRole').value,
          password: $('newPassword').value,
        },
      });
      $('createUserForm').reset();
      fb.textContent = 'Пользователь создан.';
      await loadUsersTable();
    } catch (err) {
      fb.textContent = err.message;
    }
  });

  $('usersTableBody').addEventListener('click', async e => {
    const btn = e.target.closest('[data-del-user]');
    if (!btn) return;
    const uid = btn.dataset.delUser;
    if (!confirm('Удалить этого пользователя?')) return;
    try {
      await apiFetch(`/api/users/${uid}`, { method: 'DELETE' });
      await loadUsersTable();
    } catch (err) {
      alert(err.message);
    }
  });
}
