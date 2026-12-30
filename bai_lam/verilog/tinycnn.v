// NGAY 9 - TOP: noi cac khoi thanh mang hoan chinh
`include "hex/tham_so.vh"
module tinycnn (
  input  wire              clk,
  input  wire              rst,
  input  wire              x_we,       // host ghi 8 diem vao
  input  wire [2:0]        x_waddr,
  input  wire signed [7:0] x_wdata,
  input  wire              start,
  output wire              done,
  output wire [1:0]        lop
);
  // ---------- ROM tham so: nap tu file HEX cua Ngay 6 ----------
  reg signed [7:0]  w1 [0:2], w2 [0:5], w3 [0:11];
  reg signed [31:0] b1 [0:0], b2 [0:2], b3 [0:3];
  initial begin
    $readmemh("hex/w1.hex", w1);  $readmemh("hex/b1.hex", b1);
    $readmemh("hex/w2.hex", w2);  $readmemh("hex/b2.hex", b2);
    $readmemh("hex/w3.hex", w3);  $readmemh("hex/b3.hex", b3);
  end

  // ---------- Bo dem du lieu giua cac tang ----------
  reg signed [7:0] x_buf  [0:7];
  reg signed [7:0] a1_buf [0:2];
  reg signed [8:0] g_buf  [0:2];
  always @(posedge clk) if (x_we) x_buf[x_waddr] <= x_wdata;

  wire [3:0] xa1, wa1;  wire [1:0] ba1;
  wire v1, vp;          wire signed [31:0] d1, dp;   wire signed [7:0] q1;
  // TODO: Tang 1: conv1d(8,3,1) -> maxpool -> requant(REQ1)

  reg [1:0] n1;  reg start2;
  // TODO: Ghi q1 vao a1_buf; ghi xong so thu 3 thi phat xung start2 cho Conv2

  wire [3:0] xa2, wa2;  wire [1:0] ba2;
  wire v2, vg;          wire signed [31:0] d2;   wire signed [7:0] q2;   wire signed [8:0] dg;
  // TODO: Tang 2: conv1d(3,2,3) -> requant(REQ2) -> gap

  reg [1:0] n2;  reg start3;
  // TODO: Ghi dg vao g_buf; ghi xong so thu 3 thi phat xung start3 cho FC

  wire [3:0] xa3, wa3;  wire [1:0] ba3;
  wire v3;              wire signed [31:0] d3;
  // TODO: Tang 3: FC = conv1d(3,3,4), x 9 bit, khong ReLU -> argmax
endmodule
