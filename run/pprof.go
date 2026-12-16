package run

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"slices"
	"strconv"

	"github.com/xhd2015/dot-pkgs/go-pkgs/server/pprof"
	lessflags "github.com/xhd2015/less-flags"
)

func runServerCommand(ctx context.Context, args []string, stdout io.Writer) error {
	if len(args) == 0 || wantsServerHelp(args[0]) {
		_, err := fmt.Fprint(stdout, "Usage: dsh-go server pprof <subcommand> [options]\n\nManage Go runtime diagnostics on a running dsh-go server.\n")
		return err
	}
	if args[0] != "pprof" {
		return fmt.Errorf("unknown server subcommand %q. Run 'dsh-go server --help'", args[0])
	}
	args = args[1:]
	const command = "dsh-go server pprof"
	connectionHelp := fmt.Sprintf(`Connection options:
  -p, --port PORT   target loopback port (default %d)
      --token TOKEN bearer token (default $%s)
  -h, --help        show help
`, DefaultPort, EnvToken)
	if len(args) == 0 || wantsServerHelp(args[0]) {
		_, err := fmt.Fprint(stdout, pprof.Help(command, "")+connectionHelp)
		return err
	}
	if args[0] == "--skill" {
		if len(args) == 2 && wantsServerHelp(args[1]) {
			_, err := fmt.Fprint(stdout, pprof.Help(command, "")+connectionHelp)
			return err
		}
		if len(args) != 1 {
			return fmt.Errorf("--skill does not take arguments. Run '%s --help' for usage", command)
		}
		return pprof.WriteSkill(stdout, pprof.SkillOptions{CommandPrefix: command})
	}
	request := pprof.Request{Action: args[0]}
	if !slices.Contains(pprof.Actions(), request.Action) {
		return fmt.Errorf("unknown pprof subcommand %q. Run '%s --help'", request.Action, command)
	}
	port := DefaultPort
	token := os.Getenv(EnvToken)
	parser := lessflags.Int("-p,--port", &port).String("--token", &token)
	if pprof.WritesFile(request.Action) {
		parser = parser.String("--out", &request.Out)
	}
	if pprof.Timed(request.Action) {
		parser = parser.String("--seconds", &request.Seconds)
	}
	remain, err := parser.Help("-h,--help", pprof.Help(command, request.Action)+connectionHelp).
		HelpNoExit().Parse(args[1:])
	if errors.Is(err, lessflags.ErrHelp) {
		return nil
	}
	if err != nil {
		return err
	}
	if len(remain) > 0 {
		return fmt.Errorf("unexpected argument %q. Run '%s %s --help'", remain[0], command, request.Action)
	}
	if port < 1 || port > 65535 {
		return fmt.Errorf("--port must be between 1 and 65535")
	}
	client := pprof.Client{
		BaseURL:     "http://" + net.JoinHostPort(DefaultHost, strconv.Itoa(port)),
		BearerToken: token,
		Command:     command,
	}
	return client.Run(ctx, request, stdout)
}

func wantsServerHelp(arg string) bool {
	return arg == "-h" || arg == "--help" || arg == "help"
}
