require "../spec_helper"
require "./support/stub_server"

module LangChain::Providers
  describe SSEReader do
    it "émet chaque payload data:" do
      io = IO::Memory.new("data: un\n\ndata: deux\n\n")
      events = [] of String
      SSEReader.each_event(io) { |e| events << e }
      events.should eq(["un", "deux"])
    end

    it "ignore le marqueur [DONE], les lignes vides et les autres champs" do
      io = IO::Memory.new(<<-SSE)
        event: message_start
        : un commentaire

        data: {"ok":true}
        id: 42
        data: [DONE]
        SSE
      events = [] of String
      SSEReader.each_event(io) { |e| events << e }
      events.should eq([%({"ok":true})])
    end

    it "tolère les fins de ligne CRLF (strip)" do
      io = IO::Memory.new("data: bonjour\r\n\r\n")
      events = [] of String
      SSEReader.each_event(io) { |e| events << e }
      events.should eq(["bonjour"])
    end

    it "accepte data: sans espace après les deux-points (spec SSE)" do
      io = IO::Memory.new(%(data:{"compact":true}\n\ndata: suite\n\n))
      events = [] of String
      SSEReader.each_event(io) { |e| events << e }
      events.should eq([%({"compact":true}), "suite"])
    end

    it "lit un vrai flux HTTP de bout en bout" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << "data: alpha\n\n"
        context.response.flush
        context.response << "data: beta\n\n"
        context.response.flush
        context.response << "data: [DONE]\n\n"
      end.start

      events = [] of String
      client = HTTP::Client.new(URI.parse(server.base_url))
      client.post("/stream", body: "") do |response|
        SSEReader.each_event(response.body_io) { |e| events << e }
      end

      events.should eq(["alpha", "beta"])
      server.close
    end
  end
end
