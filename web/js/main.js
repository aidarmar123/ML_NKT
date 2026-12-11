/** Application bootstrap, navigation, drag-and-drop, and theme handling. */

import { apiFetch } from './api.js';
import {
  applyRolePermissions,
  getCurrentUser,
  initUsersAdminHandlers,
  loadUsersTable,
  login,
  logout,
  restoreSession,
} from './auth.js';
import {
  checkServerHealth,
  exportEngineerReport,
  exportFilteredCSV,
  initFieldAutocomplete,
  selectFieldFilter,
  loadLatestRun,
  loadRunsHistory,
  openWellModal,
  renderAll,
  renderTable,
  showValidationBanner,
  state,
  uploadFile,
} from './dashboard.js';

const $ = id => document.getElementById(id);

const PAGE_TITLES = {
  overview: 'Обзор и реестр скважин',
  top20: 'ТОП-20 критичных скважин',
  analytics: 'Аналитика и метрики модели',
  users: 'Управление пользователями',
};

function switchView(viewId) {
  document.querySelectorAll('.nav-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.view === viewId);
  });
  document.querySelectorAll('.view').forEach(v => {
    v.classList.toggle('active', v.id === `view-${viewId}`);
  });
  $('pageTitle').textContent = PAGE_TITLES[viewId] || 'Прогноз коррозии НКТ';

  if (viewId === 'analytics') loadRunsHistory();
  if (viewId === 'users') loadUsersTable();
}

async function enterApp(user) {
  applyRolePermissions(user);
  $('loginScreen').hidden = true;
  $('appShell').hidden = false;
  switchView('overview');
  renderAll();
  await checkServerHealth();
  await loadLatestRun();
  await loadRunsHistory();
}

function showLoginScreen() {
  $('appShell').hidden = true;
  $('loginScreen').hidden = false;
  $('loginError').hidden = true;
  $('loginPassword').value = '';
}

function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('theme', theme);
  const label = theme === 'dark' ? '☀ Светлая' : '☾ Тёмная';
  if ($('themeToggle')) $('themeToggle').textContent = label;
  if ($('loginThemeToggle')) $('loginThemeToggle').textContent = label;
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute('data-theme');
  applyTheme(cur === 'dark' ? 'light' : 'dark');
}

/* ---------- Init Events ---------- */

applyTheme(localStorage.getItem('theme') || 'dark');
$('themeToggle')?.addEventListener('click', toggleTheme);
$('loginThemeToggle')?.addEventListener('click', toggleTheme);

function applyDevMode(enabled) {
  localStorage.setItem('corr_dev_mode', enabled ? '1' : '0');
  const btn = $('devModeToggle');
  const bar = $('devMetricsBar');
  if (btn) btn.classList.toggle('active', enabled);
  if (bar) bar.hidden = !enabled;
}

applyDevMode(localStorage.getItem('corr_dev_mode') === '1');
$('devModeToggle').addEventListener('click', () => {
  const cur = localStorage.getItem('corr_dev_mode') === '1';
  applyDevMode(!cur);
});


$('loginForm').addEventListener('submit', async e => {
  e.preventDefault();
  $('loginError').hidden = true;
  try {
    const user = await login($('loginUsername').value.trim(), $('loginPassword').value);
    await enterApp(user);
  } catch (err) {
    $('loginError').textContent = err.message;
    $('loginError').hidden = false;
  }
});

document.querySelectorAll('[data-quick-user]').forEach(btn => {
  btn.addEventListener('click', async () => {
    $('loginUsername').value = btn.dataset.quickUser;
    $('loginPassword').value = btn.dataset.quickPass;
    $('loginError').hidden = true;
    try {
      const user = await login(btn.dataset.quickUser, btn.dataset.quickPass);
      await enterApp(user);
    } catch (err) {
      $('loginError').textContent = err.message;
      $('loginError').hidden = false;
    }
  });
});

async function handleLogout() {
  await logout();
  state.rows = [];
  state.top20Only = false;
  if ($('top20ToggleBtn')) $('top20ToggleBtn').classList.remove('active');
  showLoginScreen();
}

$('logoutBtn')?.addEventListener('click', handleLogout);
$('topbarLogoutBtn')?.addEventListener('click', handleLogout);
window.addEventListener('corr:unauthorized', () => {
  showLoginScreen();
});

$('mainNav').addEventListener('click', e => {
  const btn = e.target.closest('.nav-btn');
  if (!btn || btn.hidden) return;
  switchView(btn.dataset.view);
});

$('quickReloadModelBtn').addEventListener('click', async () => {
  try {
    await apiFetch('/reload-model', { method: 'POST' });
    await checkServerHealth();
    showValidationBanner('warn', 'Модели ML_NKT перезагружены.');
  } catch (err) {
    showValidationBanner('error', err.message);
  }
});

$('fileInput').addEventListener('change', async e => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    await uploadFile(file);
  } catch (err) {
    showValidationBanner('error', err.message);
  }
  e.target.value = '';
});

// Drag-and-drop upload for admin & engineer
const dropZone = $('dropZone');
dropZone.addEventListener('dragover', e => {
  const user = getCurrentUser();
  if (!user || !['admin', 'engineer'].includes(user.role)) return;
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', async e => {
  dropZone.classList.remove('drag-over');
  const user = getCurrentUser();
  if (!user || !['admin', 'engineer'].includes(user.role)) return;
  e.preventDefault();
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  try {
    await uploadFile(file);
  } catch (err) {
    showValidationBanner('error', err.message);
  }
});

$('validationClose').addEventListener('click', () => showValidationBanner(null, ''));
$('searchInput').addEventListener('input', () => { state.page = 1; renderTable(); });
$('zoneFilter').addEventListener('change', () => { state.page = 1; renderTable(); });
initFieldAutocomplete();

$('top20ToggleBtn')?.addEventListener('click', () => {
  state.top20Only = !state.top20Only;
  $('top20ToggleBtn').classList.toggle('active', state.top20Only);
  if (state.top20Only) {
    state.sort = { key: 'risk', dir: 'desc' };
  }
  state.page = 1;
  renderTable();
});

$('resetFiltersBtn').addEventListener('click', () => {
  $('searchInput').value = '';
  $('zoneFilter').value = 'all';
  state.top20Only = false;
  $('top20ToggleBtn')?.classList.remove('active');
  selectFieldFilter('all');
});

document.querySelectorAll('.data-table th.sortable').forEach(th => {
  th.addEventListener('click', () => {
    const key = th.dataset.sort;
    if (state.sort.key === key) {
      state.sort.dir = state.sort.dir === 'asc' ? 'desc' : 'asc';
    } else {
      state.sort.key = key;
      state.sort.dir = key === 'risk' || key === 'rate' ? 'desc' : 'asc';
    }
    renderTable();
  });
});

$('tableBody').addEventListener('click', e => {
  const tr = e.target.closest('tr[data-row-index]');
  if (tr) openWellModal(tr.dataset.rowIndex);
});

$('top20Body')?.addEventListener('click', e => {
  const tr = e.target.closest('tr[data-row-index]');
  if (tr) openWellModal(tr.dataset.rowIndex);
});

$('modalClose').addEventListener('click', () => $('wellModal').classList.remove('open'));
$('wellModal').addEventListener('click', e => {
  if (e.target.id === 'wellModal') $('wellModal').classList.remove('open');
});

$('exportBtn').addEventListener('click', exportFilteredCSV);
$('reportBtn')?.addEventListener('click', exportEngineerReport);
$('top20ReportBtn')?.addEventListener('click', exportEngineerReport);

initUsersAdminHandlers();

// Start
restoreSession().then(user => {
  if (user) enterApp(user);
  else showLoginScreen();
});
