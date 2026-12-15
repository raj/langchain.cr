require "../spec_helper"
require "./support/stub_server"

module LangChain::Providers
  describe SSEReader do
    it "emits each data: payload" do
      io = IO::Memory.new("data: one\n\ndata: two\n\n")
      events = [] of String
      SSEReader.each_event(io) { |e| events << e }
      events.should eq(["one", "two"])
    end

    it "ignores the [DONE] marker, blank lines and other fields" do
      io = IO::Memory.new(<<-SSE)
        event: message_start
        : a comment

        data: {"ok":true}
        id: 42
        data: [DONE]
        SSE
      events = [] of String
      SSEReader.each_event(io) { |e| events << e }
      events.should eq([%({"ok":true})])
    end

    it "tolerates CRLF line endings (strip)" do
      io = IO::Memory.new("data: hello\r\n\r\n")
      events = [] of String
      SSEReader.each_event(io) { |e| events << e }
      events.should eq(["hello"])
    end

    it "accepts data: without a space after the colon (SSE spec)" do
      io = IO::Memory.new(%(data:{"compact":true}\n\ndata: next\n\n))
      events = [] of String
      SSEReader.each_event(io) { |e| events << e }
      events.should eq([%({"compact":true}), "next"])
    end

    it "reads a real HTTP stream end to end" do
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
