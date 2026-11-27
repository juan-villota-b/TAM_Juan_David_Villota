package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	gcpu "github.com/shirou/gopsutil/v4/cpu"
	gdisk "github.com/shirou/gopsutil/v4/disk"
	ghost "github.com/shirou/gopsutil/v4/host"
	gload "github.com/shirou/gopsutil/v4/load"
	gmem "github.com/shirou/gopsutil/v4/mem"
	gnet "github.com/shirou/gopsutil/v4/net"
)

/* ------------------------------------------------------------------ types */

type Host struct {
	Name   string `json:"name"`
	Model  string `json:"model"`
	OS     string `json:"os"`
	Kernel string `json:"kernel"`
	Arch   string `json:"arch"`
	Uptime uint64 `json:"uptime"`
	Boot   int64  `json:"boot"`
}

type CPU struct {
	Pct      float64   `json:"pct"`
	Per      []float64 `json:"per"`
	Load     []float64 `json:"load"`
	Freq     []int     `json:"freq"`
	Governor string    `json:"gov"`
	Cores    int       `json:"cores"`
}

type Mem struct {
	Total     uint64  `json:"total"`
	Used      uint64  `json:"used"`
	Available uint64  `json:"avail"`
	Free      uint64  `json:"free"`
	Buffers   uint64  `json:"buf"`
	Cached    uint64  `json:"cache"`
	Pct       float64 `json:"pct"`
	SwapTotal uint64  `json:"swap_total"`
	SwapUsed  uint64  `json:"swap_used"`
	SwapPct   float64 `json:"swap_pct"`
}

type FS struct {
	Mount  string  `json:"m"`
	FSType string  `json:"f"`
	Total  uint64  `json:"total"`
	Used   uint64  `json:"used"`
	Pct    float64 `json:"pct"`
}

type Disk struct {
	FS         []FS   `json:"fs"`
	ReadBps    uint64 `json:"rb"`
	WriteBps   uint64 `json:"wb"`
	ReadTotal  uint64 `json:"rt"`
	WriteTotal uint64 `json:"wt"`
}

type Temp struct {
	Name string  `json:"n"`
	C    float64 `json:"c"`
}

type Rail struct {
	Name string `json:"n"`
	MV   uint64 `json:"mv"`
}

type Power struct {
	Online      bool    `json:"online"`
	Present     bool    `json:"present"`
	CurrentLim  int     `json:"limit_ma"`
	PMICTemp    float64 `json:"pmic_temp"`
	DesignMV    int     `json:"design_mv"`
	Rails       []Rail  `json:"rails"`
}

type Iface struct {
	Name    string   `json:"n"`
	Up      bool     `json:"up"`
	Speed   int      `json:"speed"`
	IPv4    []string `json:"v4"`
	IPv6    []string `json:"v6"`
	MAC     string   `json:"mac"`
	RxBps   uint64   `json:"rx"`
	TxBps   uint64   `json:"tx"`
	RxTotal uint64   `json:"rxt"`
	TxTotal uint64   `json:"txt"`
}

type Net struct {
	Ifaces []Iface `json:"ifaces"`
}

type Wifi struct {
	Connected bool    `json:"on"`
	SSID      string  `json:"ssid"`
	Freq      float64 `json:"freq"`
	SignalDBM int     `json:"dbm"`
	SignalPct int     `json:"pct"`
	TxRate    string  `json:"tx"`
	RxRate    string  `json:"rx"`
	IFace     string  `json:"iface"`
}

type Lat struct {
	GW   *float64 `json:"gw"`
	Inet *float64 `json:"inet"`
}

type Proc struct {
	PID     int32   `json:"pid"`
	User    string  `json:"user"`
	Name    string  `json:"name"`
	CPU     float64 `json:"cpu"`
	RSS     uint64  `json:"rss"`
	Threads int32   `json:"thr"`
}

type Procs struct {
	Total   int    `json:"total"`
	Threads int    `json:"threads"`
	Zombies int    `json:"zombies"`
	TopCPU  []Proc `json:"top_cpu"`
	TopMem  []Proc `json:"top_mem"`
}

type Svc struct {
	Running int      `json:"running"`
	Failed  []string `json:"failed"`
}

type DockerC struct {
	Name   string `json:"name"`
	Image  string `json:"image"`
	State  string `json:"state"`
	Status string `json:"status"`
	Ports  string `json:"ports"`
	CPU    string `json:"cpu"`
	Mem    string `json:"mem"`
	MemPct string `json:"mem_pct"`
}

type TsPeer struct {
	Name   string `json:"name"`
	OS     string `json:"os"`
	IP     string `json:"ip"`
	Online bool   `json:"online"`
}

type Tailscale struct {
	State  string   `json:"state"`
	IP     string   `json:"ip"`
	Online bool     `json:"online"`
	Peers  []TsPeer `json:"peers"`
}

type Session struct {
	User  string `json:"user"`
	TTY   string `json:"tty"`
	Since string `json:"since"`
	From  string `json:"from"`
}

type Sess struct {
	List []Session `json:"list"`
	SSH  int       `json:"ssh"`
}

type USBDev struct {
	Bus  string `json:"bus"`
	Dev  string `json:"dev"`
	ID   string `json:"id"`
	Name string `json:"name"`
}

type BlockDev struct {
	Name  string `json:"name"`
	Size  string `json:"size"`
	Type  string `json:"type"`
	Mount string `json:"mount"`
}

type Periph struct {
	USB   []USBDev   `json:"usb"`
	Block []BlockDev `json:"block"`
}

type Upd struct {
	Count int      `json:"count"`
	List  []string `json:"list"`
}

type Snapshot struct {
	TS        int64     `json:"ts"`
	Host      Host      `json:"host"`
	CPU       CPU       `json:"cpu"`
	Mem       Mem       `json:"mem"`
	Disk      Disk      `json:"disk"`
	Temps     []Temp    `json:"temps"`
	Power     Power     `json:"power"`
	Net       Net       `json:"net"`
	Wifi      Wifi      `json:"wifi"`
	Lat       Lat       `json:"lat"`
	Procs     Procs     `json:"procs"`
	Svc       Svc       `json:"svc"`
	Docker    []DockerC `json:"docker"`
	Tailscale Tailscale `json:"tailscale"`
	Sess      Sess      `json:"sess"`
	Periph    Periph    `json:"periph"`
	Upd       Upd       `json:"upd"`
}

/* --------------------------------------------------------------- collector */

type Collector struct {
	mu      sync.RWMutex
	snap    Snapshot
	uidName map[uint32]string

	prevNetT  time.Time
	prevNet   map[string][2]uint64
	prevDiskT time.Time
	prevDisk  [2]uint64

	prevProcs map[int32]uint64
	prevProcT time.Time
}

func NewCollector() *Collector {
	c := &Collector{
		uidName:   map[uint32]string{},
		prevNet:   map[string][2]uint64{},
		prevProcs: map[int32]uint64{},
	}
	c.loadIdentity()
	c.loadUsers()
	// prime CPU sampling so the first real tick has a delta
	_, _ = gcpu.Percent(0, true)
	return c
}

func (c *Collector) Marshal() ([]byte, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	c.snap.TS = time.Now().UnixMilli()
	return json.Marshal(&c.snap)
}

/* ---------------------------------------------------------------- helpers */

func readFile(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

func runCmd(timeout time.Duration, name string, args ...string) string {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	out, err := exec.CommandContext(ctx, name, args...).Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

func fnum(s string) float64 {
	v, _ := strconv.ParseFloat(strings.TrimSpace(s), 64)
	return v
}

func unum(s string) uint64 {
	v, _ := strconv.ParseUint(strings.TrimSpace(s), 10, 64)
	return v
}

func mapModel(raw string) string {
	raw = strings.Trim(raw, "\x00 \t\r\n")
	switch raw {
	case "sun55iw3":
		return "Orange Pi 4A · T527"
	case "":
		return "Orange Pi"
	}
	return raw
}

func (c *Collector) loadIdentity() {
	hi, err := ghost.Info()
	h := Host{Model: mapModel(readFile("/proc/device-tree/model"))}
	if err == nil {
		h.Name = hi.Hostname
		h.OS = strings.TrimSpace(hi.Platform + " " + hi.PlatformVersion)
		h.Kernel = hi.KernelVersion
		h.Arch = hi.KernelArch
		h.Uptime = hi.Uptime
		h.Boot = int64(hi.BootTime)
	}
	c.mu.Lock()
	c.snap.Host = h
	c.mu.Unlock()
}

func (c *Collector) loadUsers() {
	b, err := os.ReadFile("/etc/passwd")
	if err != nil {
		return
	}
	names := map[uint32]string{}
	for _, line := range strings.Split(string(b), "\n") {
		parts := strings.Split(line, ":")
		if len(parts) < 3 {
			continue
		}
		uid, err := strconv.ParseUint(parts[2], 10, 32)
		if err != nil {
			continue
		}
		names[uint32(uid)] = parts[0]
	}
	c.mu.Lock()
	c.uidName = names
	c.mu.Unlock()
}

func (c *Collector) userName(uid uint32) string {
	c.mu.RLock()
	name, ok := c.uidName[uid]
	c.mu.RUnlock()
	if ok {
		return name
	}
	return strconv.FormatUint(uint64(uid), 10)
}

/* --------------------------------------------------------------- collectors */

func (c *Collector) CollectFast() {
	per, _ := gcpu.Percent(0, true)
	total := 0.0
	for _, v := range per {
		total += v
	}
	if len(per) > 0 {
		total /= float64(len(per))
	}

	avg, _ := gload.Avg()
	vm, _ := gmem.VirtualMemory()
	sw, _ := gmem.SwapMemory()

	freqs := []int{}
	for i := 0; i < len(per); i++ {
		raw := readFile(fmt.Sprintf("/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", i))
		freqs = append(freqs, int(unum(raw)/1000))
	}
	governor := readFile("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")

	fsList := []FS{}
	if parts, err := gdisk.Partitions(false); err == nil {
		for _, p := range parts {
			switch p.Fstype {
			case "ext4", "ext3", "xfs", "btrfs", "vfat", "f2fs", "zfs":
			default:
				continue
			}
			u, err := gdisk.Usage(p.Mountpoint)
			if err != nil || u.Total == 0 {
				continue
			}
			fsList = append(fsList, FS{
				Mount:  p.Mountpoint,
				FSType: p.Fstype,
				Total:  u.Total,
				Used:   u.Used,
				Pct:    round1(u.UsedPercent),
			})
		}
	}
	sort.Slice(fsList, func(i, j int) bool { return fsList[i].Total > fsList[j].Total })

	var readTotal, writeTotal uint64
	if io, err := gdisk.IOCounters(); err == nil {
		for _, v := range io {
			readTotal += v.ReadBytes
			writeTotal += v.WriteBytes
		}
	}
	now := time.Now()
	var rb, wb uint64
	if !c.prevDiskT.IsZero() {
		dt := now.Sub(c.prevDiskT).Seconds()
		if dt > 0 {
			rb = uint64(float64(readTotal-c.prevDisk[0]) / dt)
			wb = uint64(float64(writeTotal-c.prevDisk[1]) / dt)
		}
	}
	c.prevDiskT = now
	c.prevDisk = [2]uint64{readTotal, writeTotal}

	// temperatures
	temps := []Temp{}
	for _, zone := range globSorted("/sys/class/thermal/thermal_zone*") {
		name := readFile(zone + "/type")
		raw := readFile(zone + "/temp")
		if name == "" || raw == "" {
			continue
		}
		temps = append(temps, Temp{Name: name, C: round1(float64(unum(raw)) / 1000.0)})
	}

	c.mu.Lock()
	c.snap.CPU = CPU{
		Pct:      round1(total),
		Per:      roundAll(per),
		Load:     []float64{round2(avg.Load1), round2(avg.Load5), round2(avg.Load15)},
		Freq:     freqs,
		Governor: governor,
		Cores:    len(per),
	}
	c.snap.Mem = Mem{
		Total:     vm.Total,
		Used:      vm.Total - vm.Available,
		Available: vm.Available,
		Free:      vm.Free,
		Buffers:   vm.Buffers,
		Cached:    vm.Cached,
		Pct:       round1(vm.UsedPercent),
		SwapTotal: sw.Total,
		SwapUsed:  sw.Used,
		SwapPct:   round1(sw.UsedPercent),
	}
	c.snap.Disk = Disk{FS: fsList, ReadBps: rb, WriteBps: wb, ReadTotal: readTotal, WriteTotal: writeTotal}
	c.snap.Temps = temps
	c.mu.Unlock()
}

func (c *Collector) CollectNet() {
	io, _ := gnet.IOCounters(true)
	ifaces, _ := gnet.Interfaces()

	rates := map[string][2]uint64{}
	now := time.Now()
	dt := now.Sub(c.prevNetT).Seconds()
	for _, s := range io {
		if dt > 0 {
			if prev, ok := c.prevNet[s.Name]; ok {
				rates[s.Name] = [2]uint64{
					uint64(float64(s.BytesRecv-prev[0]) / dt),
					uint64(float64(s.BytesSent-prev[1]) / dt),
				}
			}
		}
		c.prevNet[s.Name] = [2]uint64{s.BytesRecv, s.BytesSent}
	}
	c.prevNetT = now

	out := []Iface{}
	for _, it := range ifaces {
		if skipIface(it.Name) {
			continue
		}
		v4, v6 := []string{}, []string{}
		mac := ""
		for _, a := range it.Addrs {
			addr := strings.Split(a.Addr, "/")[0]
			switch {
			case strings.Contains(a.Addr, ":") && !strings.HasPrefix(addr, "fe80"):
				v6 = append(v6, addr)
			case !strings.Contains(a.Addr, ":"):
				v4 = append(v4, addr)
				if mac == "" && len(a.Addr) == 17 {
					mac = a.Addr
				}
			}
		}
		// interface MAC lives in HardwareAddr, not Addrs
		mac = it.HardwareAddr
		r := rates[it.Name]
		out = append(out, Iface{
			Name: it.Name, Up: ifaceUp(it.Name, it.Flags),
			Speed: ifaceSpeed(it.Name), IPv4: v4, IPv6: v6, MAC: mac,
			RxBps: r[0], TxBps: r[1],
			RxTotal: totalFor(io, it.Name, 0), TxTotal: totalFor(io, it.Name, 1),
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })

	c.mu.Lock()
	c.snap.Net = Net{Ifaces: out}
	c.mu.Unlock()
}

func (c *Collector) CollectWifi() {
	w := Wifi{IFace: "wlan0"}
	txt := runCmd(3*time.Second, "iw", "dev", "wlan0", "link")
	if txt == "" || strings.Contains(txt, "Not connected") {
		c.mu.Lock()
		c.snap.Wifi = w
		c.mu.Unlock()
		return
	}
	w.Connected = true
	for _, line := range strings.Split(txt, "\n") {
		line = strings.TrimSpace(line)
		switch {
		case strings.HasPrefix(line, "SSID:"):
			w.SSID = strings.TrimSpace(strings.TrimPrefix(line, "SSID:"))
		case strings.HasPrefix(line, "freq:"):
			w.Freq = fnum(strings.TrimPrefix(line, "freq:"))
		case strings.HasPrefix(line, "signal:"):
			w.SignalDBM = int(fnum(strings.Fields(strings.TrimPrefix(line, "signal:"))[0]))
			w.SignalPct = clampInt(2*(w.SignalDBM+100), 0, 100)
		case strings.HasPrefix(line, "tx bitrate:"):
			w.TxRate = strings.TrimSpace(strings.TrimPrefix(line, "tx bitrate:"))
		case strings.HasPrefix(line, "rx bitrate:"):
			w.RxRate = strings.TrimSpace(strings.TrimPrefix(line, "rx bitrate:"))
		}
	}
	c.mu.Lock()
	c.snap.Wifi = w
	c.mu.Unlock()
}

func (c *Collector) CollectPower() {
	p := Power{}
	base := "/sys/class/power_supply/axp2202-usb"
	if readFile(base+"/online") == "1" {
		p.Online = true
	}
	if readFile(base+"/present") == "1" {
		p.Present = true
	}
	p.CurrentLim = int(unum(readFile(base + "/input_current_limit")))
	p.DesignMV = int(unum(readFile(base + "/voltage_min_design")))
	p.PMICTemp = round1(float64(unum(readFile(base+"/temp"))) / 10.0)

	rails := []Rail{}
	for _, r := range globSorted("/sys/class/regulator/regulator.*") {
		name := readFile(r + "/name")
		if name == "" || name == "regulator-dummy" || strings.HasPrefix(name, "pio-") {
			continue
		}
		mv := unum(readFile(r + "/microvolts")) / 1000
		if mv == 0 {
			continue
		}
		rails = append(rails, Rail{Name: name, MV: mv})
	}
	sort.Slice(rails, func(i, j int) bool { return rails[i].Name < rails[j].Name })
	if len(rails) > 10 {
		rails = rails[:10]
	}
	p.Rails = rails

	c.mu.Lock()
	c.snap.Power = p
	c.mu.Unlock()
}

func (c *Collector) CollectLatency() {
	gw := defaultGateway()
	var gwMs, inetMs *float64
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		if gw != "" {
			gwMs = ping(gw)
		}
	}()
	go func() {
		defer wg.Done()
		inetMs = ping("1.1.1.1")
	}()
	wg.Wait()

	c.mu.Lock()
	c.snap.Lat = Lat{GW: gwMs, Inet: inetMs}
	c.mu.Unlock()
}

func (c *Collector) CollectProcs() {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return
	}
	now := time.Now()
	elapsed := 0.0
	if !c.prevProcT.IsZero() {
		elapsed = now.Sub(c.prevProcT).Seconds()
	}
	c.prevProcT = now

	const clockTicks = 100.0 // USER_HZ
	pageSize := uint64(os.Getpagesize())

	type prow struct {
		pid     int32
		uid     uint32
		name    string
		ticks   uint64
		rss     uint64
		threads int32
		zombie  bool
	}

	rows := make([]prow, 0, 256)
	seen := make(map[int32]bool, 256)

	for _, e := range entries {
		name := e.Name()
		pid64, err := strconv.ParseInt(name, 10, 32)
		if err != nil {
			continue
		}
		pid := int32(pid64)
		seen[pid] = true

		raw, err := os.ReadFile("/proc/" + name + "/stat")
		if err != nil {
			continue
		}
		s := string(raw)
		op := strings.IndexByte(s, '(')
		rp := strings.LastIndexByte(s, ')')
		if op < 0 || rp < 0 || rp+2 >= len(s) {
			continue
		}
		fields := strings.Fields(s[rp+2:])
		if len(fields) < 22 {
			continue
		}
		threads, _ := strconv.ParseInt(fields[17], 10, 32)
		rssPages, _ := strconv.ParseUint(fields[21], 10, 64)
		ut, _ := strconv.ParseUint(fields[11], 10, 64)
		st, _ := strconv.ParseUint(fields[12], 10, 64)

		var uid uint32
		if info, err := e.Info(); err == nil {
			if stt, ok := info.Sys().(*syscall.Stat_t); ok {
				uid = stt.Uid
			}
		}

		rows = append(rows, prow{
			pid:     pid,
			uid:     uid,
			name:    strings.TrimSpace(s[op+1 : rp]),
			ticks:   ut + st,
			rss:     rssPages * pageSize,
			threads: int32(threads),
			zombie:  fields[0] == "Z",
		})
	}

	out := make([]Proc, 0, len(rows))
	threads, zombies := 0, 0
	for _, r := range rows {
		var cpuPct float64
		if prev, ok := c.prevProcs[r.pid]; ok && elapsed > 0 && r.ticks >= prev {
			cpuPct = float64(r.ticks-prev) / (elapsed * clockTicks) * 100.0
		}
		c.prevProcs[r.pid] = r.ticks
		if r.zombie {
			zombies++
		}
		threads += int(r.threads)
		out = append(out, Proc{
			PID: r.pid, User: c.userName(r.uid), Name: r.name,
			CPU: round1(cpuPct), RSS: r.rss, Threads: r.threads,
		})
	}
	for pid := range c.prevProcs {
		if !seen[pid] {
			delete(c.prevProcs, pid)
		}
	}

	topCPU := append([]Proc(nil), out...)
	sort.Slice(topCPU, func(i, j int) bool { return topCPU[i].CPU > topCPU[j].CPU })
	if len(topCPU) > 8 {
		topCPU = topCPU[:8]
	}

	topMem := append([]Proc(nil), out...)
	sort.Slice(topMem, func(i, j int) bool { return topMem[i].RSS > topMem[j].RSS })
	if len(topMem) > 8 {
		topMem = topMem[:8]
	}

	c.mu.Lock()
	c.snap.Procs = Procs{Total: len(out), Threads: threads, Zombies: zombies, TopCPU: topCPU, TopMem: topMem}
	c.mu.Unlock()
}

func (c *Collector) CollectServices() {
	running := runCmd(5*time.Second, "systemctl", "list-units", "--type=service", "--state=running", "--no-legend", "--plain")
	failed := runCmd(5*time.Second, "systemctl", "list-units", "--type=service", "--state=failed", "--no-legend", "--plain")
	count := 0
	for _, l := range strings.Split(running, "\n") {
		if strings.TrimSpace(l) != "" {
			count++
		}
	}
	bad := []string{}
	for _, l := range strings.Split(failed, "\n") {
		f := strings.Fields(l)
		if len(f) > 0 {
			bad = append(bad, f[0])
		}
	}
	c.mu.Lock()
	c.snap.Svc = Svc{Running: count, Failed: bad}
	c.mu.Unlock()
}

func (c *Collector) CollectDocker() {
	raw := runCmd(6*time.Second, "docker", "ps", "--format", "{{json .}}")
	type dp struct {
		Names  string `json:"Names"`
		Image  string `json:"Image"`
		State  string `json:"State"`
		Status string `json:"Status"`
		Ports  string `json:"Ports"`
	}
	items := []dp{}
	for _, line := range strings.Split(raw, "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var d dp
		if json.Unmarshal([]byte(line), &d) == nil {
			items = append(items, d)
		}
	}
	stats := map[string]DockerC{}
	if len(items) > 0 {
		sraw := runCmd(12*time.Second, "docker", "stats", "--no-stream", "--format", "{{json .}}")
		for _, line := range strings.Split(sraw, "\n") {
			if strings.TrimSpace(line) == "" {
				continue
			}
			var s struct {
				Name   string `json:"Name"`
				CPUP   string `json:"CPUPerc"`
				Mem    string `json:"MemUsage"`
				MemPct string `json:"MemPerc"`
			}
			if json.Unmarshal([]byte(line), &s) == nil {
				stats[s.Name] = DockerC{CPU: s.CPUP, Mem: s.Mem, MemPct: s.MemPct}
			}
		}
	}
	out := []DockerC{}
	for _, it := range items {
		st := stats[it.Names]
		out = append(out, DockerC{
			Name: it.Names, Image: it.Image, State: it.State, Status: it.Status, Ports: it.Ports,
			CPU: st.CPU, Mem: st.Mem, MemPct: st.MemPct,
		})
	}
	c.mu.Lock()
	c.snap.Docker = out
	c.mu.Unlock()
}

func (c *Collector) CollectTailscale() {
	raw := runCmd(5*time.Second, "tailscale", "status", "--json")
	t := Tailscale{State: "unavailable"}
	if raw != "" {
		var d struct {
			BackendState string `json:"BackendState"`
			Self         struct {
				TailscaleIPs []string `json:"TailscaleIPs"`
				Online       bool     `json:"Online"`
			} `json:"Self"`
			Peer map[string]struct {
				HostName     string   `json:"HostName"`
				OS           string   `json:"OS"`
				TailscaleIPs []string `json:"TailscaleIPs"`
				Online       bool     `json:"Online"`
			} `json:"Peer"`
		}
		if json.Unmarshal([]byte(raw), &d) == nil {
			t.State = d.BackendState
			t.Online = d.Self.Online
			if len(d.Self.TailscaleIPs) > 0 {
				t.IP = d.Self.TailscaleIPs[0]
			}
			for _, p := range d.Peer {
				ip := ""
				if len(p.TailscaleIPs) > 0 {
					ip = p.TailscaleIPs[0]
				}
				t.Peers = append(t.Peers, TsPeer{Name: p.HostName, OS: p.OS, IP: ip, Online: p.Online})
			}
			sort.Slice(t.Peers, func(i, j int) bool { return t.Peers[i].Name < t.Peers[j].Name })
		}
	}
	c.mu.Lock()
	c.snap.Tailscale = t
	c.mu.Unlock()
}

func (c *Collector) CollectSessions() {
	raw := runCmd(3*time.Second, "who")
	list := []Session{}
	for _, line := range strings.Split(raw, "\n") {
		f := strings.Fields(line)
		if len(f) < 5 {
			continue
		}
		list = append(list, Session{
			User: f[0], TTY: f[1],
			Since: f[2] + " " + f[3],
			From:  strings.Trim(strings.Join(f[4:], " "), "()"),
		})
	}
	ss := runCmd(3*time.Second, "ss", "-Htn", "state", "established", "( sport = :22 )")
	ssh := 0
	for _, l := range strings.Split(ss, "\n") {
		if strings.TrimSpace(l) != "" {
			ssh++
		}
	}
	c.mu.Lock()
	c.snap.Sess = Sess{List: list, SSH: ssh}
	c.mu.Unlock()
}

func (c *Collector) CollectPeriph() {
	usb := []USBDev{}
	for _, line := range strings.Split(runCmd(3*time.Second, "lsusb"), "\n") {
		// Bus 001 Device 002: ID 1a40:0101 Terminus Technology Inc. Hub
		f := strings.Fields(line)
		if len(f) < 7 || f[0] != "Bus" {
			continue
		}
		usb = append(usb, USBDev{
			Bus: f[1], Dev: f[3], ID: f[5],
			Name: strings.Join(f[6:], " "),
		})
	}

	block := []BlockDev{}
	raw := runCmd(3*time.Second, "lsblk", "-P", "-o", "NAME,SIZE,TYPE,MOUNTPOINT")
	for _, line := range strings.Split(raw, "\n") {
		m := map[string]string{}
		for _, kv := range strings.Fields(line) {
			parts := strings.SplitN(kv, "=", 2)
			if len(parts) == 2 {
				m[parts[0]] = strings.Trim(parts[1], `"`)
			}
		}
		if m["NAME"] == "" {
			continue
		}
		block = append(block, BlockDev{Name: m["NAME"], Size: m["SIZE"], Type: m["TYPE"], Mount: m["MOUNTPOINT"]})
	}

	c.mu.Lock()
	c.snap.Periph = Periph{USB: usb, Block: block}
	c.mu.Unlock()
}

func (c *Collector) CollectUpdates() {
	raw := runCmd(60*time.Second, "apt-get", "-s", "-o", "Debug::NoLocking=1", "upgrade")
	names := []string{}
	for _, line := range strings.Split(raw, "\n") {
		if strings.HasPrefix(line, "Inst ") {
			f := strings.Fields(line)
			if len(f) > 1 {
				names = append(names, f[1])
			}
		}
	}
	if len(names) > 12 {
		names = names[:12]
	}
	c.mu.Lock()
	c.snap.Upd = Upd{Count: len(names), List: names}
	c.mu.Unlock()
}

/* ---------------------------------------------------------------- plumbing */

func (c *Collector) Start() {
	tickIfWatched := func(d time.Duration, fn func()) {
		go func() {
			run := func() {
				if watchers.Load() > 0 {
					fn()
				}
			}
			run()
			t := time.NewTicker(d)
			defer t.Stop()
			for range t.C {
				run()
			}
		}()
	}

	tickAdaptive := func(active, idle time.Duration, fn func()) {
		go func() {
			fn()
			for {
				d := active
				if watchers.Load() == 0 {
					d = idle
				}
				time.Sleep(d)
				fn()
			}
		}()
	}

	// cheap baseline: 2 s while somebody watches, 15 s when idle
	tickAdaptive(2*time.Second, 15*time.Second, c.CollectFast)
	tickAdaptive(2*time.Second, 15*time.Second, c.CollectNet)

	// heavy: only while a dashboard is connected
	tickIfWatched(4*time.Second, c.CollectProcs)
	tickIfWatched(5*time.Second, c.CollectPower)
	tickIfWatched(4*time.Second, c.CollectWifi)
	tickIfWatched(5*time.Second, c.CollectLatency)
	tickIfWatched(10*time.Second, c.CollectSessions)
	tickIfWatched(20*time.Second, c.CollectServices)
	tickIfWatched(20*time.Second, c.CollectDocker)
	tickIfWatched(20*time.Second, c.CollectTailscale)
	tickIfWatched(60*time.Second, c.CollectPeriph)
	tickIfWatched(1*time.Hour, c.CollectUpdates)
	tickIfWatched(1*time.Hour, c.loadUsers)
}

// CollectAllNow refreshes every collector once, used when a dashboard opens
// after the daemon has been idle.
func (c *Collector) CollectAllNow() {
	var wg sync.WaitGroup
	for _, fn := range []func(){
		c.CollectFast, c.CollectNet, c.CollectProcs, c.CollectPower,
		c.CollectWifi, c.CollectLatency, c.CollectSessions, c.CollectServices,
		c.CollectDocker, c.CollectTailscale, c.CollectPeriph,
	} {
		wg.Add(1)
		go func(f func()) {
			defer wg.Done()
			f()
		}(fn)
	}
	wg.Wait()
}

/* ------------------------------------------------------------------- utils */

func globSorted(pattern string) []string {
	m, _ := filepath.Glob(pattern)
	sort.Strings(m)
	return m
}

func ifaceSpeed(name string) int {
	v := int(unum(readFile("/sys/class/net/" + name + "/speed")))
	if v < 0 || v > 1000000 {
		return 0
	}
	return v
}

// ifaceUp reports the operational state, not the administrative IFF_UP flag:
// an Ethernet port with no cable keeps IFF_UP but has carrier 0.
func ifaceUp(name string, flags []string) bool {
	if c := readFile("/sys/class/net/" + name + "/carrier"); c != "" {
		return c == "1"
	}
	if s := readFile("/sys/class/net/" + name + "/operstate"); s != "" {
		return s == "up"
	}
	return flags != nil && hasFlag(flags, "up")
}

func skipIface(name string) bool {
	if name == "lo" {
		return true
	}
	for _, p := range []string{"veth", "br-", "docker", "ip6", "sit", "ip_vti", "tunl"} {
		if strings.HasPrefix(name, p) {
			return true
		}
	}
	return false
}

func hasFlag(flags []string, want string) bool {
	for _, f := range flags {
		if f == want {
			return true
		}
	}
	return false
}

func totalFor(io []gnet.IOCountersStat, name string, dir int) uint64 {
	for _, s := range io {
		if s.Name == name {
			if dir == 0 {
				return s.BytesRecv
			}
			return s.BytesSent
		}
	}
	return 0
}

func defaultGateway() string {
	b, err := os.ReadFile("/proc/net/route")
	if err != nil {
		return ""
	}
	for _, line := range strings.Split(string(b), "\n")[1:] {
		f := strings.Fields(line)
		if len(f) < 3 || f[1] != "00000000" {
			continue
		}
		hex := f[2]
		if len(hex) != 8 {
			continue
		}
		var ip [4]uint64
		for i := 0; i < 4; i++ {
			v, _ := strconv.ParseUint(hex[i*2:i*2+2], 16, 8)
			ip[i] = v
		}
		return fmt.Sprintf("%d.%d.%d.%d", ip[3], ip[2], ip[1], ip[0])
	}
	return ""
}

func ping(host string) *float64 {
	out := runCmd(3*time.Second, "ping", "-n", "-c", "1", "-W", "1", host)
	i := strings.Index(out, "time=")
	if i < 0 {
		return nil
	}
	rest := out[i+5:]
	end := strings.IndexAny(rest, " ms")
	if end < 0 {
		return nil
	}
	v, err := strconv.ParseFloat(rest[:end], 64)
	if err != nil {
		return nil
	}
	v = round1(v)
	return &v
}

func round1(v float64) float64 { return float64(int64(v*10+0.5)) / 10 }
func round2(v float64) float64 { return float64(int64(v*100+0.5)) / 100 }

func roundAll(v []float64) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = round1(x)
	}
	return out
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
