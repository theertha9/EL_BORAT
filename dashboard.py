"""BORAT desktop dashboard. Run: python dashboard.py"""
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from dataclasses import fields
import threading, queue, webbrowser
from pathlib import Path
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from borat_workstation.settings import Settings, read_repository_sample
from borat_workstation.acquisition import check_device, calibrate, check_calibration, device_session, read_v, reset, sweep
from borat_workstation.workflow import run

LABELS={
'v_start':'Start E (V vs SCE)','v_vertex':'Vertex E (V vs SCE)','v_end':'End E (V vs SCE)','scan_rate_v_per_s':'Scan rate (V/s)','step_v':'Potential step (V)','n_cycles':'Cycles per repeat','n_repeats':'Repeats','equilibration_s':'Initial hold (s)','settle_s':'Step settling (s)','averages':'Readings averaged / step','rf_ohm':'TIA Rf (Ω)','dummy_ohm':'Dummy RE–WE resistance (Ω)','tracking_limit_v':'Max tracking error (V)','current_limit_ma':'Max current (mA)','tia_limit_v':'Max TIA output (V)','ce_limit_v':'Max CE output (V)','ce_divider_ratio':'CE divider factor','temperature_interval_s':'Temperature interval (s)','ntc_r0_ohm':'NTC R25 (Ω)','ntc_beta_k':'NTC beta (K)','ntc_offset_c':'NTC correction (°C)','analyte':'Analyte','concentration_m':'Analyte (mol/L)','electrolyte':'Electrolyte','electrolyte_m':'Electrolyte (mol/L)','solvent':'Solvent','electrode_area_cm2':'Measured WE area (cm²; 0 = unknown)','sample_area_cm2':'Assumed sample area (cm²)','filter_window':'Smoothing window (odd)','peak_prominence_ua':'Peak prominence (µA)','notes':'Experiment notes'}
GROUPS=[('Sweep & timing',list(LABELS)[:10]),('Potentiostat & safeguards',list(LABELS)[10:17]),('Temperature',list(LABELS)[17:21]),('Chemistry & analysis',list(LABELS)[21:])]
class App:
    def __init__(self,root):
        self.root=root; root.title('BORAT | Electrochemical Workstation'); root.geometry('1250x820'); root.minsize(880,620)
        self.q=queue.Queue(); self.stop=threading.Event(); self.busy=False; self.cal=None; self.report_path=None; self.rows=[]; self.results=[]; self.csv_path=None; self.buttons=[]
        style=ttk.Style(root); style.theme_use('clam'); style.configure('TFrame',background='#edf2f5'); style.configure('TLabel',background='#edf2f5',foreground='#203747'); style.configure('Header.TLabel',font=('Segoe UI',20,'bold'),foreground='#143950'); style.configure('KPI.TLabel',font=('Segoe UI',15,'bold')); style.configure('TButton',padding=5)
        top=ttk.Frame(root,padding=12); top.pack(fill='x'); ttk.Label(top,text='BORAT  /  Electrochemical Workstation',style='Header.TLabel').pack(anchor='w'); ttk.Label(top,text='ExpEYES-17 • TL072 potentiostat • graphite / calomel • temperature').pack(anchor='w')
        self.mode=tk.StringVar(value='sample'); self.status=tk.StringVar(value='Offline — choose data source'); self.path_text=tk.StringVar(value='No CSV selected'); self.preview=tk.StringVar(value=''); self.manual_pv=tk.StringVar(value='0.0')
        modebar=ttk.Frame(root,padding=(12,0,12,8)); modebar.pack(fill='x'); ttk.Label(modebar,text='DATA SOURCE').pack(side='left',padx=(0,8))
        self.mode_controls=[]
        for value,label in [('sample','Repository sample'),('live','Live experiment'),('import','Import CSV')]:
            b=ttk.Radiobutton(modebar,text=label,variable=self.mode,value=value,command=self.mode_changed); b.pack(side='left',padx=6); self.mode_controls.append(b)
        self.add_button(modebar,'Choose CSV',self.choose_csv).pack(side='left',padx=4); ttk.Label(modebar,textvariable=self.status).pack(side='right')
        panes=ttk.Panedwindow(root,orient='horizontal'); panes.pack(fill='both',expand=True,padx=12,pady=(0,8)); left=ttk.Frame(panes,width=415); right=ttk.Frame(panes); panes.add(left,weight=1); panes.add(right,weight=3)
        # Settings scroll independently from charts.
        cv=tk.Canvas(left,width=400,highlightthickness=0,background='#edf2f5'); sb=ttk.Scrollbar(left,orient='vertical',command=cv.yview); sb.pack(side='right',fill='y'); cv.pack(side='left',fill='both',expand=True); cv.configure(yscrollcommand=sb.set); content=ttk.Frame(cv,padding=6); win=cv.create_window((0,0),window=content,anchor='nw'); content.bind('<Configure>',lambda e:cv.configure(scrollregion=cv.bbox('all'))); cv.bind('<Configure>',lambda e:cv.itemconfigure(win,width=e.width))
        ttk.Label(content,textvariable=self.preview,wraplength=350).pack(fill='x',pady=(0,4)); self.vars={}; self.entries={}; defaults=Settings()
        for title,keys in GROUPS:
            group=ttk.LabelFrame(content,text=title,padding=6); group.pack(fill='x',pady=4); group.columnconfigure(1,weight=1)
            for row,k in enumerate(keys):
                ttk.Label(group,text=LABELS[k],wraplength=210).grid(row=row,column=0,sticky='w',pady=3); var=tk.StringVar(value=str(getattr(defaults,k))); self.vars[k]=var; entry=ttk.Entry(group,textvariable=var,width=15); entry.grid(row=row,column=1,sticky='ew',padx=4); self.entries[k]=entry
        self.add_button(content,'Preview sweep settings',self.preview_settings).pack(fill='x',pady=3)
        box=ttk.LabelFrame(content,text='Hardware setup and calibration',padding=6); box.pack(fill='x',pady=6)
        ttk.Label(box,text='Open physical CE switch for connection checks. Close only when a dummy cell or validated chemical cell is ready. 0 V is not disconnection.',wraplength=330).pack(fill='x')
        self.add_button(box,'Check USB / A1 / A2 / A3',self.device_check).pack(fill='x',pady=3)
        manual=ttk.Frame(box); manual.pack(fill='x'); ttk.Label(manual,text='PV1 (V), dummy only').pack(side='left'); ttk.Entry(manual,textvariable=self.manual_pv,width=8).pack(side='left'); self.add_button(manual,'Pulse/test',self.pv_test).pack(side='right')
        self.dummy_confirm=tk.BooleanVar(value=False); self.live_confirm=tk.BooleanVar(value=False)
        ttk.Checkbutton(box,text='Dummy wired; supply and CE monitor checked',variable=self.dummy_confirm).pack(anchor='w'); self.add_button(box,'Run dummy-cell calibration',self.do_cal).pack(fill='x',pady=3)
        ttk.Checkbutton(box,text='Scope / RC stability, NTC and wiring verified',variable=self.live_confirm).pack(anchor='w'); ttk.Label(box,text='Recheck after changing hardware. Calibration expires after 1 h. Never disconnect USB as a substitute for opening CE.',wraplength=330).pack(fill='x')
        self.add_button(content,'START experiment / analysis',self.start).pack(fill='x',pady=6)
        kpis=ttk.Frame(right,padding=4); kpis.pack(fill='x'); self.kpi={}
        for i,k in enumerate(['Potential (V)','Current (µA)','Temperature (°C)','Tracking (mV)']):
            cell=ttk.Frame(kpis,padding=5); cell.grid(row=0,column=i,sticky='nsew'); kpis.columnconfigure(i,weight=1); ttk.Label(cell,text=k).pack(); var=tk.StringVar(value='—'); self.kpi[k]=var; ttk.Label(cell,textvariable=var,style='KPI.TLabel').pack()
        tabs=ttk.Notebook(right); tabs.pack(fill='both',expand=True); chart=ttk.Frame(tabs); logtab=ttk.Frame(tabs); resulttab=ttk.Frame(tabs); tabs.add(chart,text='Plots'); tabs.add(logtab,text='Activity / hardware audit'); tabs.add(resulttab,text='Results / peak metrics')
        self.fig=Figure(figsize=(7,5),dpi=95,layout='constrained'); self.axes=self.fig.subplots(2,2); self.canvas=FigureCanvasTkAgg(self.fig,master=chart); self.canvas.get_tk_widget().pack(fill='both',expand=True)
        self.log=tk.Text(logtab,wrap='word',height=12); self.log.pack(fill='both',expand=True); self.metrics=tk.Text(resulttab,wrap='word'); self.metrics.pack(fill='both',expand=True)
        footer=ttk.Frame(root,padding=(12,0,12,8)); footer.pack(side='bottom',fill='x',before=panes); self.stop_button=ttk.Button(footer,text='STOP (then open CE switch)',command=self.request_stop,state='disabled'); self.stop_button.pack(side='left'); self.add_button(footer,'START',self.start).pack(side='left',padx=5); self.add_button(footer,'Open detailed report',self.open_report).pack(side='left',padx=5); self.add_button(footer,'Open output folder',self.open_folder).pack(side='left',padx=5); ttk.Label(footer,textvariable=self.path_text).pack(side='right')
        root.protocol('WM_DELETE_WINDOW',self.close); self.mode_changed(); self.plot(); root.after(100,self.poll)
    def add_button(self,parent,text,cmd):
        b=ttk.Button(parent,text=text,command=cmd); self.buttons.append(b); return b
    def settings(self):
        default=Settings(); values={}
        # Sample/import runs do not depend on unused live hardware fields.
        for f in fields(default):
            raw=self.vars[f.name].get(); values[f.name]=type(getattr(default,f.name))(raw)
        return Settings(**values)
    def mode_changed(self):
        mode=self.mode.get(); self.status.set({'sample':'Offline — synthetic repository model','live':'Live — calibration required','import':'Offline — select CSV'}[mode]); self.rows=[]; self.plot()
        for k,entry in self.entries.items():
            entry.configure(state='normal' if mode=='live' or k in ('n_repeats','sample_area_cm2','filter_window','peak_prominence_ua') else 'disabled')
        if mode=='sample':
            try:
                path,cfg=read_repository_sample(); self.vars['n_repeats'].set(cfg['n_repeats']); self.preview.set(f'Repository settings: {cfg["v_start"]} → {cfg["v_vertex"]} → {cfg["v_end"]} V; {cfg["scan_rate_v_per_s"]} V/s; {cfg["step_v"]} V step. Live sweep fields ignored in sample mode.')
            except Exception as ex: self.preview.set(str(ex))
        elif mode=='live': self.preview.set('Live settings apply. PV1 = −E; A1 reference, A2 current, A3 CE monitor, SEN temperature.')
        else: self.preview.set('Imported CSV is analyzed as recorded; no new voltage sweeps.')
    def preview_settings(self):
        try:
            if self.mode.get()!='live': self.mode_changed(); return
            s=self.settings().validate(True); p=sweep(s); self.preview.set(f'{len(p)} points per repeat, {p[-1][2]:.2f} s nominal sweep; PV1 {(-s.v_start):+.3f} → {(-s.v_vertex):+.3f} → {(-s.v_end):+.3f} V.')
        except Exception as ex: messagebox.showerror('Settings',str(ex))
    def choose_csv(self):
        f=filedialog.askopenfilename(filetypes=[('CSV','*.csv')]);
        if f: self.csv_path=Path(f); self.path_text.set(self.csv_path.name); self.mode.set('import'); self.mode_changed()
    def launch(self,fn):
        if self.busy: return
        self.busy=True; self.stop.clear(); self.stop_button.configure(state='normal')
        for w in self.buttons+self.mode_controls+list(self.entries.values()): w.configure(state='disabled')
        def worker():
            try: self.q.put(('done',fn()))
            except Exception as ex: self.q.put(('error',str(ex)))
            finally: self.q.put(('idle',None))
        threading.Thread(target=worker,daemon=True).start()
    def device_check(self):
        if self.mode.get()!='live': messagebox.showinfo('Mode','Select Live experiment first.'); return
        if not messagebox.askokcancel('Safety','Open the physical CE switch before checking USB.'): return
        self.cal=None; self.launch(lambda: ('device',check_device()))
    def pv_test(self):
        if self.mode.get()!='live' or not self.dummy_confirm.get(): messagebox.showerror('Safety','Select Live and confirm dummy-cell wiring.'); return
        try:
            v=float(self.manual_pv.get()); s=self.settings().validate(True)
            if not -.2<=v<=.2: raise ValueError('Dummy PV1 test limited to ±0.2 V')
        except Exception as ex: messagebox.showerror('Settings',str(ex)); return
        if not messagebox.askokcancel('Dummy only','Confirm actual chemical cell is disconnected; dummy cell attached. Output resets to 0 V after brief test.'): return
        self.cal=None
        def job():
            with device_session() as p:
                try:
                    p.set_pv1(v); self.stop.wait(.3); a,b,c=[read_v(p,x) for x in ('A1','A2','A3')]; return 'device',{'PV1_command_v':v,'A1_v':a,'A2_v':b,'A3_v':c,'note':'PV1 reset attempted; open CE switch'}
                finally: reset(p)
        self.launch(job)
    def do_cal(self):
        if self.mode.get()!='live' or not self.dummy_confirm.get(): messagebox.showerror('Calibration','Confirm dummy setup in Live mode.'); return
        try: s=self.settings().validate(True)
        except Exception as ex: messagebox.showerror('Settings',str(ex)); return
        if not messagebox.askokcancel('Calibration','Chemical cell disconnected? Connect only the resistive dummy cell and close CE switch.'): return
        self.cal=None; self.launch(lambda:('calibration',calibrate(s,self.stop)))
    def start(self):
        try:
            mode=self.mode.get(); s=self.settings().validate(mode=='live'); cal=self.cal
            if mode=='import' and not self.csv_path: raise ValueError('Select a CSV file first')
            if mode=='live':
                check_calibration(s,cal)
                if not self.live_confirm.get(): raise ValueError('Confirm scope, RC stability, temperature calibration and wiring')
                if not messagebox.askokcancel('Live experiment','Confirm dummy removed, chemical cell installed, CE switch ready, supervisor present. Open CE switch immediately if faults occur.'): return
        except Exception as ex: messagebox.showerror('Cannot start',str(ex)); return
        self.rows=[]; self.results=[]; self.report_path=None; [v.set('—') for v in self.kpi.values()]; self.metrics.delete('1.0','end'); self.status.set('Running '+mode); self.plot(); self.launch(lambda:('report',run(mode,s,self.stop,lambda k,p:self.q.put((k,p)),cal,self.csv_path)))
    def request_stop(self): self.stop.set(); self.status.set('Stopping — open physical CE switch if live')
    def write_log(self,text): self.log.insert('end',str(text)+'\n'); self.log.see('end')
    def poll(self):
        import json
        dirty=False
        while True:
            try: kind,payload=self.q.get_nowait()
            except queue.Empty: break
            if kind=='sample': self.rows.append(payload); self.update_kpi(payload); dirty=True
            elif kind=='log':
                self.write_log(payload)
                if str(payload).startswith('Run '): self.rows=[]; dirty=True
            elif kind=='result':
                path,meta,m=payload; self.results.append(payload); self.metrics.insert('end',f'{path.parent.name} — {meta["source"]}\n'+json.dumps(m,indent=2)+'\n\n'); self.metrics.see('end')
                processed=path.parent/'processed.csv'
                if processed.exists():
                    self.rows=pd.read_csv(processed).to_dict('records'); dirty=True
                    if self.rows: self.update_kpi(self.rows[-1])
            elif kind=='done':
                label,data=payload
                if label=='calibration': self.cal=data if data['passed'] else None; self.status.set('Dummy calibration PASSED' if self.cal else 'Dummy calibration FAILED'); self.write_log(json.dumps(data,indent=2))
                elif label=='device': self.status.set('USB response received — not a circuit validation'); self.write_log(json.dumps(data,indent=2))
                elif label=='report':
                    self.report_path=data[0]; self.status.set(('SYNTHETIC sample' if self.mode.get()=='sample' else 'Imported CSV' if self.mode.get()=='import' else 'Live session')+' — inspect report'); self.write_log(self.report_path)
            elif kind=='error': self.status.set('Error — check activity'); self.write_log(payload); messagebox.showerror('BORAT',payload)
            elif kind=='idle':
                self.busy=False; self.stop_button.configure(state='disabled')
                for w in self.buttons+self.mode_controls: w.configure(state='normal')
                for k,w in self.entries.items(): w.configure(state='normal' if self.mode.get()=='live' or k in ('n_repeats','sample_area_cm2','filter_window','peak_prominence_ua') else 'disabled')
        if dirty: self.plot()
        self.root.after(150,self.poll)
    def update_kpi(self,r):
        for k,col,mult in [('Potential (V)','v_meas_v',1),('Current (µA)','current_ua',1),('Temperature (°C)','temp_c',1),('Tracking (mV)','tracking_error_v',1000)]:
            v=r.get(col)
            if v is not None and pd.notna(v): self.kpi[k].set(f'{v*mult:.3f}')
            elif col!='temp_c': self.kpi[k].set('—')
    def plot(self):
        for a in self.axes.flat: a.clear(); a.grid(alpha=.2)
        a,b,c,d=self.axes.flat; a.set(xlabel='Potential (V)',ylabel='Current (µA)',title='Cyclic voltammogram'); b.set(xlabel='Time (s) / index',ylabel='Potential (V)',title='Potential sweep'); c.set(xlabel='Time (s) / index',ylabel='Current (µA)',title='Current response'); d.set(xlabel='Time (s) / index',ylabel='Temperature (°C)',title='Temperature')
        if self.rows:
            df=pd.DataFrame(self.rows); x=df.t_rel_s if 't_rel_s' in df else range(len(df)); a.plot(df.v_meas_v,df.current_ua,label='Raw'); b.plot(x,df.v_meas_v,label='Measured'); c.plot(x,df.current_ua)
            if 'v_cmd_v' in df: b.plot(x,df.v_cmd_v,'--',label='Command'); b.legend(fontsize=7)
            if 'filtered_current_ua' in df: a.plot(df.v_meas_v,df.filtered_current_ua,label='Filtered'); a.legend(fontsize=7)
            if 'temp_c' in df:
                valid=df.temp_c.notna(); tx=df.temp_timestamp_s if 'temp_timestamp_s' in df else pd.Series(x); d.plot(tx[valid],df.temp_c[valid],'.-')
        self.fig.suptitle({'sample':'REPOSITORY SYNTHETIC SAMPLE — NOT MEASURED','live':'LIVE MODE — VERIFY COMPLETION','import':'IMPORTED DATA — PROVENANCE UNVERIFIED'}[self.mode.get()], fontsize=10, fontweight='bold'); self.canvas.draw_idle()
    def open_report(self):
        if self.report_path: webbrowser.open(self.report_path.resolve().as_uri())
        else: messagebox.showinfo('Report','Run an experiment or sample analysis first.')
    def open_folder(self):
        if self.report_path: webbrowser.open(self.report_path.parent.resolve().as_uri())
        else: messagebox.showinfo('Output','No output yet.')
    def close(self):
        if self.busy: self.request_stop(); messagebox.showinfo('Stopping','Open physical CE switch if live. Wait for worker to finish before closing.'); return
        self.root.destroy()

if __name__=='__main__':
    root=tk.Tk(); App(root); root.mainloop()
