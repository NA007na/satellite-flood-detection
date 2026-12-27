/*
 * fappt-sat.cc  -  FAPPT satellite downlink scenario for ns-3 (tested target: ns-3.45)
 *
 * Copy to <ns-3>/scratch/ and build with ./ns3 build.
 * Run:  ./ns3 run "fappt-sat --jobs=/path/jobs.csv --out=/path/results.csv"
 *
 * jobs.csv (written by src/ns3_bridge.py on Windows):
 *   J,<job_id>,<rate_bps>,<delay_s>,<loss>,<seed>      one line per job
 *   P,<pkt_id>,<app_bytes>,<send_time_s>              packets of the preceding job
 *
 * For every job a fresh 2-node topology is built:
 *   satellite --(PointToPoint: DataRate, Delay)--> ground station
 * Packet loss: RateErrorModel (per packet) on the ground-station NetDevice.
 * The satellite sends UDP datagrams of exactly <app_bytes> at <send_time_s>; the first
 * 4 bytes carry pkt_id. The ground station logs  job_id,pkt_id,rx_time  for every packet
 * that arrives. Lost packets are simply absent from results.csv.
 */
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("FapptSat");

struct Pkt
{
    uint32_t id;
    uint32_t size;
    double t;
};

struct Job
{
    std::string id;
    uint64_t rate;
    double delay;
    double loss;
    uint32_t seed;
    std::vector<Pkt> pkts;
};

static std::ofstream g_out;
static std::string g_job;

static void
RxCallback(Ptr<Socket> s)
{
    Ptr<Packet> p;
    while ((p = s->Recv()))
    {
        uint8_t buf[4];
        p->CopyData(buf, 4);
        uint32_t id = buf[0] | (buf[1] << 8) | (buf[2] << 16) | (buf[3] << 24);
        g_out << g_job << "," << id << "," << Simulator::Now().GetSeconds() << "\n";
    }
}

static void
SendOne(Ptr<Socket> s, uint32_t id, uint32_t size)
{
    std::vector<uint8_t> buf(size, 0);
    buf[0] = id & 0xff;
    buf[1] = (id >> 8) & 0xff;
    buf[2] = (id >> 16) & 0xff;
    buf[3] = (id >> 24) & 0xff;
    s->Send(Create<Packet>(buf.data(), size));
}

static void
RunJob(const Job& j)
{
    RngSeedManager::SetSeed(12345);
    RngSeedManager::SetRun(j.seed);
    g_job = j.id;

    NodeContainer nodes;
    nodes.Create(2);  // 0 = satellite, 1 = ground station
    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate(j.rate)));
    p2p.SetChannelAttribute("Delay", TimeValue(Seconds(j.delay)));
    p2p.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", StringValue("100000p"));
    NetDeviceContainer dev = p2p.Install(nodes);

    Ptr<RateErrorModel> em = CreateObject<RateErrorModel>();
    em->SetAttribute("ErrorUnit", StringValue("ERROR_UNIT_PACKET"));
    em->SetAttribute("ErrorRate", DoubleValue(j.loss));
    dev.Get(1)->SetAttribute("ReceiveErrorModel", PointerValue(em));

    InternetStackHelper stack;
    stack.Install(nodes);
    Ipv4AddressHelper addr;
    addr.SetBase("10.1.1.0", "255.255.255.252");
    Ipv4InterfaceContainer ifs = addr.Assign(dev);

    TypeId tid = TypeId::LookupByName("ns3::UdpSocketFactory");
    Ptr<Socket> rx = Socket::CreateSocket(nodes.Get(1), tid);
    rx->Bind(InetSocketAddress(Ipv4Address::GetAny(), 9000));
    rx->SetRecvCallback(MakeCallback(&RxCallback));
    Ptr<Socket> tx = Socket::CreateSocket(nodes.Get(0), tid);
    // (UdpSocketImpl in ns-3.45 has no SndBufSize attribute; UDP sends are not buffer-limited.)
    tx->Connect(InetSocketAddress(ifs.GetAddress(1), 9000));

    double last = 0;
    for (const auto& p : j.pkts)
    {
        Simulator::Schedule(Seconds(p.t), &SendOne, tx, p.id, p.size);
        last = std::max(last, p.t);
    }
    Simulator::Stop(Seconds(last + j.delay + 30.0));
    Simulator::Run();
    Simulator::Destroy();
}

int
main(int argc, char* argv[])
{
    std::string jobsPath = "jobs.csv";
    std::string outPath = "results.csv";
    CommandLine cmd(__FILE__);
    cmd.AddValue("jobs", "input jobs csv", jobsPath);
    cmd.AddValue("out", "output results csv", outPath);
    cmd.Parse(argc, argv);

    std::ifstream in(jobsPath);
    if (!in)
    {
        std::cerr << "cannot open " << jobsPath << std::endl;
        return 1;
    }
    std::vector<Job> jobs;
    std::string line;
    while (std::getline(in, line))
    {
        if (line.empty())
            continue;
        std::stringstream ss(line);
        std::string kind;
        std::getline(ss, kind, ',');
        if (kind == "J")
        {
            Job j;
            std::string f;
            std::getline(ss, j.id, ',');
            std::getline(ss, f, ',');
            j.rate = std::stoull(f);
            std::getline(ss, f, ',');
            j.delay = std::stod(f);
            std::getline(ss, f, ',');
            j.loss = std::stod(f);
            std::getline(ss, f, ',');
            j.seed = std::stoul(f);
            jobs.push_back(j);
        }
        else if (kind == "P" && !jobs.empty())
        {
            Pkt p;
            std::string f;
            std::getline(ss, f, ',');
            p.id = std::stoul(f);
            std::getline(ss, f, ',');
            p.size = std::stoul(f);
            std::getline(ss, f, ',');
            p.t = std::stod(f);
            jobs.back().pkts.push_back(p);
        }
    }
    g_out.open(outPath);
    g_out.precision(9);
    g_out << "job,pkt,rx_time\n";
    for (const auto& j : jobs)
    {
        RunJob(j);
    }
    g_out.close();
    std::cout << "fappt-sat: " << jobs.size() << " jobs done" << std::endl;
    return 0;
}
